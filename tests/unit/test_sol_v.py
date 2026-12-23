"""E2-v4-Sol-V with scripted models, a mock transport and fictional sources. No provider calls.

These tests prove the local rules and the call flow. They say nothing about how well a
real verifier judges; the last section records wrong judgments that still pass or fail.
"""
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import hashlib
import json
import logging
from uuid import uuid4

import httpx
import openai
import pytest
from fastapi.testclient import TestClient

from app.article import Article
from app.config import Settings
from app.domain import Context, Page, SourceDocument
from app.e3_v2 import build_spans
from app.model import (INSTRUCTIONS_V4, MODEL_ID, SCHEMA_V3, InvalidModelOutput, ModelInputLimit, ModelRequest,
                       ModelResult, ModelTimeout, ModelUnavailable, UnsupportedTopic, build_request,
                       response_parameters)
from app.sol_v import audit, pipeline
from app.sol_v.audit import check_report
from app.sol_v.pipeline import VERIFY_POLICIES, precheck_size, run_sol_v, verification_request, wire_parameters
from app.sol_v.service import DetailedUsage, SolVAdapter, SolVSettings, create_sol_v_app
from app.synthetic_demo import ARTICLE, RECEIVER_TEXT, SENDER_TEXT, TOPIC, ScriptedDemoModel
from ui.settings import UiSettings

SOL, TERRA = VERIFY_POLICIES['sol'], VERIFY_POLICIES['terra']
SPANS = build_spans(Article.model_validate(ARTICLE))
QUOTES = {1: ('sender', 'Northfield provides inventory planning and demand forecasting services.'),
          2: ('receiver', 'Harborline operates distribution centers')}


def sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True).encode()).hexdigest()


def context(sender=SENDER_TEXT):
    now = datetime.now(timezone.utc)
    return Context(uuid4(), 'test', SourceDocument('sender', (Page(1, sender),), 'a' * 64, 'synthetic'),
                   SourceDocument('receiver', (Page(1, RECEIVER_TEXT),), 'b' * 64, 'synthetic'),
                   now, now + timedelta(days=1))


def base(topic=TOPIC, **kwargs):
    return build_request(context(**kwargs), topic, policy_version='e2-v4')


def complete(value, usage=None):
    return ModelResult('complete', value if isinstance(value, str) else json.dumps(value), usage)


def generated(**changes):
    return complete({'status': 'article', 'article': {**ARTICLE, **changes}, 'reason_code': None})


def rejected(reason='essential_premise_unsupported'):
    return complete({'status': 'unsupported_topic', 'article': None, 'reason_code': reason})


def claim(i, text, subject, status='supported', evidence=()):
    return {'id': i, 'claim': text, 'subject': subject, 'status': status, 'evidence': list(evidence)}


def report(**changes):
    """A complete accepting report for ARTICLE: spans 1 and 2 carry the facts, the last one is an invitation."""
    spans = [{'id': s.id, 'kind': 'proposal', 'claims': [], 'proposals': [1]} for s in SPANS]
    spans[1].update(kind='factual', claims=[2], proposals=[])
    spans[2].update(kind='factual', claims=[1], proposals=[])
    spans[-1].update(kind='nonfactual', proposals=[])
    return {'topic_status': 'eligible',
            'evidence': [{'id': i, 'role': role, 'page_number': 1, 'excerpt': quote}
                         for i, (role, quote) in QUOTES.items()],
            'claims': [claim(1, 'Northfield provides inventory planning services', 'sender', evidence=[1]),
                       claim(2, 'Harborline operates distribution centers', 'receiver', evidence=[2])],
            'proposals': [{'id': 1, 'modality': 'conditional', 'compatibility': 'compatible',
                           'relevance': 'relevant', 'evidence': [1, 2]}],
            'spans': spans, 'roles_ok': True, 'topic_relevant': True, **changes}


def edited(edit):
    value = report()
    edit(value)
    return value


def check(value, spans=SPANS):
    return check_report(value if isinstance(value, ModelResult) else complete(value), base(), spans)


class Script:
    """Plays responses in order. `seconds` is how long each call takes."""
    def __init__(self, *responses, seconds=(0, 0)):
        self.responses, self.seconds = list(responses), seconds
        self.requests, self.timeouts, self.now = [], [], 0

    def generate(self, request, timeout_s):
        self.now += self.seconds[len(self.requests)]
        self.requests.append(request)
        self.timeouts.append(timeout_s)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    @property
    def stages(self):
        return [request.policy_version for request in self.requests]


def run(script, deadline=1000, **kwargs):
    return run_sol_v(base(), script, deadline, monotonic=lambda: script.now, **kwargs)


# Requests and preserved configurations

def test_generation_request_is_the_approved_sol_request():
    """The digest is the one recorded for S01 in the completed E2-v4-Sol run."""
    params = wire_parameters(base())
    assert sha(params) == '7035da2ab7e448cb2b8682696b089daf5cf7060f19760197caff2c4c0dca2771'
    assert params['instructions'] == INSTRUCTIONS_V4 and params['text']['format']['schema'] == SCHEMA_V3


@pytest.mark.parametrize('verifier,model', [('sol', 'gpt-6.2-sol'), ('terra', 'gpt-6.1-terra')])
def test_verifier_request(verifier, model):
    request = verification_request(base(), SPANS, verifier)
    params, data = wire_parameters(request), json.loads(request.data)
    assert {k: v for k, v in params.items() if k not in ('instructions', 'input', 'text')} == {
        'model': model, 'reasoning': {'effort': 'low'}, 'service_tier': 'default', 'store': False, 'tools': [],
        'tool_choice': 'none', 'max_output_tokens': 2000, 'truncation': 'disabled'}
    assert params['text']['format'] == {'type': 'json_schema', 'name': 'evidence_report_v1', 'strict': True,
                                        'schema': audit.REPORT_SCHEMA}
    original = json.loads(base().data)
    assert (data['topic'], data['sources']) == (original['topic'], original['sources'])
    assert [s['text'] for s in data['spans']] == [s.text for s in SPANS]
    assert {s['field'] for s in data['spans']} == {'headline', 'lead', 'body[0]', 'body[1]', 'body[2]',
                                                   'call_to_action'}


def test_verifiers_differ_in_the_model_only():
    sol, terra = (wire_parameters(verification_request(base(), SPANS, name)) for name in ('sol', 'terra'))
    assert (sol.pop('model'), terra.pop('model')) == ('gpt-6.2-sol', 'gpt-6.1-terra') and sol == terra


def test_schema_copy_is_fresh():
    request = verification_request(base(), SPANS, 'sol')
    wire_parameters(request)['text']['format']['schema']['properties'].clear()
    assert wire_parameters(request)['text']['format']['schema'] == audit.REPORT_SCHEMA


def test_existing_policies_are_unchanged_and_do_not_know_the_new_stages():
    recorded = {'e2-v3': '8347456652e35163e422d88f22a10fd17e8971497321c4b7492162cf874fda9e',
                'e3-verify-v2': '72fd9bb913a4dd1889d66cadf8fe270bad070a2caf8499267827c6d46ab1e1c8'}
    for policy, digest in recorded.items():
        assert sha(response_parameters(ModelRequest('{}', policy))) == digest
    for policy in (SOL, TERRA, 'e2-v4-sol-v'):
        with pytest.raises(ValueError, match='Unknown model policy'):
            response_parameters(ModelRequest('{}', policy))
    for policy in ('e2-v3', 'e3-repair-v2', 'sol-v-verify-v1'):
        with pytest.raises(ValueError, match='Unknown Sol-V stage'):
            wire_parameters(ModelRequest('{}', policy))


# Workflow

@pytest.mark.parametrize('verifier', ['sol', 'terra'])
def test_accepted_article_is_returned_unchanged(verifier):
    script = Script(generated(), complete(report()))
    assert run(script, verifier=verifier).model_dump(mode='json') == ARTICLE
    assert script.stages == ['e2-v4', VERIFY_POLICIES[verifier]] and script.timeouts == [25, 25]


@pytest.mark.parametrize('response,error', [
    (rejected(), UnsupportedTopic), (generated(body=['Short paragraph here.'] * 3), InvalidModelOutput),
    (generated(lead='word ' * 29), InvalidModelOutput), (generated(headline='<b>Plan</b>'), InvalidModelOutput),
    (complete('{'), InvalidModelOutput), (ModelResult('refused'), InvalidModelOutput),
    (ModelResult('incomplete'), InvalidModelOutput), (ModelTimeout('x'), ModelTimeout),
    (ModelUnavailable('x'), ModelUnavailable)])
def test_failed_generation_is_never_verified(response, error):
    script = Script(response, complete(report()))
    with pytest.raises(error):
        run(script)
    assert script.stages == ['e2-v4'] and len(script.responses) == 1


NEGATIVE = edited(lambda r: r['claims'][0].update(status='unsupported', evidence=[]))
SPARE = [generated(), complete(report())]


@pytest.mark.parametrize('response,error', [
    (complete(NEGATIVE), InvalidModelOutput), (complete('{'), InvalidModelOutput),
    (ModelResult('refused'), InvalidModelOutput), (ModelResult('incomplete'), InvalidModelOutput),
    (ModelTimeout('x'), ModelTimeout), (ModelUnavailable('x'), ModelUnavailable)])
def test_failed_verification_ends_the_request(response, error):
    """Two calls at most: usable further responses are available and stay unused."""
    script = Script(generated(), response, *SPARE)
    with pytest.raises(error):
        run(script)
    assert script.stages == ['e2-v4', SOL] and script.responses == SPARE


@pytest.mark.parametrize('seconds,deadline,calls', [
    ((25, 0), 1000, 1), ((1, 25), 1000, 2), ((20, 5), 24, 2), ((24, 0), 24, 1), ((0, 0), 0, 0)])
def test_deadlines(seconds, deadline, calls):
    script = Script(*SPARE, seconds=seconds)
    with pytest.raises(ModelTimeout):
        run(script, deadline)
    assert len(script.requests) == calls


def test_remaining_time_limits_the_verifier():
    script = Script(*SPARE, seconds=(20, 0))
    run(script, 30)
    assert script.timeouts == [25, 10]


def test_input_limit_is_checked_for_both_calls():
    sender = SENDER_TEXT + 'x' * (32_000 - precheck_size(base()))
    script = Script(*SPARE)
    with pytest.raises(ModelInputLimit):  # generation fits exactly; the verifier request is larger
        run_sol_v(base(sender=sender), script, 1000, monotonic=lambda: 0)
    assert script.stages == ['e2-v4']


def test_unknown_configuration_is_refused():
    for request, verifier in ((base(), 'mini'), (replace(base(), policy_version='e2-v3'), 'sol')):
        with pytest.raises(ValueError):
            run_sol_v(request, Script(), 1000, verifier=verifier)


# Report checks: judgments

def set_claim(**changes):
    return lambda r: r['claims'][0].update(changes)


def set_proposal(**changes):
    return lambda r: r['proposals'][0].update(changes)


def premise(status='unsupported', **changes):
    """An undocumented fact inside an otherwise acceptable conditional proposal."""
    def edit(r):
        r['claims'].append({**claim(3, 'Harborline has an existing planning process', 'receiver', status), **changes})
        r['spans'][4]['claims'] = [3]
    return edit


def test_supported_report_is_accepted():
    assert check(report()) == []


@pytest.mark.parametrize('edit,issue', [
    (set_claim(status='unsupported', evidence=[]), 'claim_unsupported'),
    (set_claim(status='contradicted'), 'claim_contradicted'), (set_claim(status='unclear'), 'claim_unclear'),
    (premise(), 'claim_unsupported'), (premise('unclear'), 'claim_unclear'),
    (set_proposal(modality='asserted'), 'proposal_modality'), (set_proposal(modality='unclear'), 'proposal_modality'),
    (set_proposal(compatibility='incompatible'), 'proposal_compatibility'),
    (set_proposal(compatibility='unclear', evidence=[]), 'proposal_compatibility'),
    (set_proposal(relevance='irrelevant'), 'proposal_relevance'),
    (lambda r: r.update(roles_ok=False), 'roles_failed'),
    (lambda r: r.update(topic_relevant=False), 'topic_not_addressed')])
def test_negative_judgments_prevent_acceptance(edit, issue):
    assert issue in check(edited(edit))


def test_evidence_must_belong_to_the_right_company():
    assert 'evidence_wrong_company' in check(edited(set_claim(subject='receiver')))
    assert 'evidence_wrong_company' in check(edited(set_claim(
        claim='Northfield provides services to Harborline', subject='both')))


def test_authentic_but_unrelated_quotation_is_not_enough():
    edit = premise('supported', claim='Harborline struggles with stockouts', evidence=[2])
    assert check(edited(edit)) == ['evidence_unrelated']


def test_figures_need_a_quotation_with_the_same_figure():
    text = 'Northfield provides inventory planning that cut costs by 40% in 2025.'
    spans = tuple(replace(s, text=text) if s.id == 2 else s for s in SPANS)
    assert check(report(), spans) == ['number_without_evidence']
    proposal = tuple(replace(s, text='A pilot could cut costs by 40%.') if s.id == 4 else s for s in SPANS)
    assert check(report(), proposal) == ['number_without_evidence']
    names = tuple(replace(s, text='Northfield provides B2B planning like Acme6.') if s.id == 2 else s for s in SPANS)
    assert check(report(), names) == []


def test_both_companies_need_a_supported_fact():
    def edit(r):
        r['claims'].pop(1)
        r['spans'][1].update(kind='factual', claims=[1])
    assert check(edited(edit)) == ['insufficient_role_evidence']


# Report checks: malformed, incomplete or inconsistent

@pytest.mark.parametrize('edit', [
    lambda r: r['spans'].pop(), lambda r: r['spans'].append(deepcopy(r['spans'][0])),
    lambda r: r['spans'][0].update(id=99), lambda r: r['spans'][0].update(id=True),
    lambda r: r['spans'][0].update(kind='factual'), lambda r: r['spans'][1].update(claims=[]),
    lambda r: r['spans'][1].update(kind='nonfactual'), lambda r: r['spans'][0].update(proposals=[]),
    lambda r: r['spans'][0].update(proposals=[7]), lambda r: r['spans'][1].update(claims=[7]),
    lambda r: r['spans'][1].update(claims=[2, 2]), lambda r: r['spans'][0].update(kind='other'),
    lambda r: r['claims'].append(claim(3, 'Harborline is never referenced', 'receiver', 'unsupported')),
    lambda r: r['claims'].append(deepcopy(r['claims'][0])), lambda r: r['claims'][0].pop('subject'),
    set_claim(evidence=[]), set_claim(evidence=[9]), set_claim(evidence=[1, 1]), set_claim(claim=' '),
    set_claim(status='contradicted', evidence=[]), set_claim(status='maybe'), set_claim(evidence='1'),
    set_proposal(evidence=[1]), set_proposal(evidence=[]), set_proposal(relevance='yes'),
    lambda r: r['evidence'][0].update(excerpt='Northfield guarantees lower costs.'),
    lambda r: r['evidence'][0].update(role='receiver'), lambda r: r['evidence'][0].update(role='other'),
    lambda r: r['evidence'][0].update(page_number=2), lambda r: r['evidence'][0].update(page_number=True),
    lambda r: r['evidence'][0].update(excerpt='a'), lambda r: r['evidence'][0].update(id=2),
    lambda r: r.update(roles_ok='yes'), lambda r: r.pop('claims'), lambda r: r.update(article=ARTICLE),
    lambda r: r.update(spans=[]), lambda r: r.update(topic_status='essential_premise_unsupported')])
def test_bad_reports_fail_closed(edit):
    with pytest.raises(InvalidModelOutput):
        check(edited(edit))


@pytest.mark.parametrize('payload', ['', '[]', 'null', '{"topic_status":"eligible","topic_status":"eligible"}',
                                     json.dumps(report())[:-40], 'x' * 70_000])
def test_undecodable_or_cut_reports_fail_closed(payload):
    with pytest.raises(InvalidModelOutput):
        check(complete(payload))


def test_verifier_can_reject_the_topic():
    empty = dict(evidence=[], claims=[], proposals=[], spans=[], roles_ok=False, topic_relevant=False)
    for reason in ('essential_premise_unsupported', 'unsafe_or_irrelevant_request'):
        with pytest.raises(UnsupportedTopic):
            check(report(topic_status=reason, **empty))


# HTTP, settings and limits

class Store:
    def __init__(self):
        self.context = context()

    def purge_expired(self, now):
        return 0

    def get_active(self, context_id, scope_id, now):
        c = self.context
        return c if c and (c.id, c.scope_id) == (context_id, scope_id) else None


def settings(**changes):
    return SolVSettings(app_mode='test', app_scope='test', **changes)


def post(model, store=None, **changes):
    store = store or Store()
    app = create_sol_v_app(settings=settings(**changes), store=store, model=model)
    with TestClient(app, base_url='http://127.0.0.1') as client:
        return client.post('/articles', json={'context_id': str(store.context.id), 'prompt': TOPIC})


@pytest.mark.parametrize('verifier', ['sol', 'terra'])
def test_http_success(verifier):
    model = Script(*SPARE)
    response = post(model, verifier=verifier)
    assert (response.status_code, response.json()) == (200, ARTICLE)
    assert response.headers['X-Artifact-Mode'] == 'experimental' and response.headers['Cache-Control'] == 'no-store'
    assert model.stages == ['e2-v4', VERIFY_POLICIES[verifier]]


@pytest.mark.parametrize('responses,calls,status,code', [
    ([rejected()], 1, 422, 'UNSUPPORTED_TOPIC'), ([generated(lead='short')], 1, 502, 'INVALID_MODEL_OUTPUT'),
    ([generated(), complete(NEGATIVE)], 2, 502, 'INVALID_MODEL_OUTPUT'),
    ([generated(), ModelResult('incomplete')], 2, 502, 'INVALID_MODEL_OUTPUT'),
    ([generated(), ModelTimeout('private')], 2, 504, 'UPSTREAM_TIMEOUT'),
    ([generated(), ModelUnavailable('private')], 2, 503, 'MODEL_UNAVAILABLE')])
def test_http_errors_are_the_existing_ones(responses, calls, status, code):
    model = Script(*responses)
    response = post(model)
    assert response.status_code == status and response.json()['error']['code'] == code
    assert len(model.requests) == calls and 'private' not in response.text and 'verif' not in response.text


def test_context_deleted_during_inference():
    store = Store()

    class Deleting(Script):
        def generate(self, request, timeout_s):
            result = super().generate(request, timeout_s)
            if len(self.requests) == 2:
                store.context = None
            return result
    context_id, model = str(store.context.id), Deleting(*SPARE)
    with TestClient(create_sol_v_app(settings=settings(), store=store, model=model),
                    base_url='http://127.0.0.1') as client:
        response = client.post('/articles', json={'context_id': context_id, 'prompt': TOPIC})
    assert response.status_code == 404


def test_selection_is_explicit(monkeypatch):
    for name in ('APP_MODE', 'APP_SCOPE', 'CONTEXT_TTL_SECONDS', 'EXTERNAL_PROCESSING_ALLOWED', 'SOL_V_VERIFIER'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('GENERATION_POLICY', 'e2-v4-sol-v')
    assert SolVSettings.from_env().verifier == 'sol' and SolVSettings.from_env().artifact_mode == 'experimental'
    with pytest.raises(ValueError):
        Settings.from_env()  # the other factories do not accept this policy
    monkeypatch.setenv('SOL_V_VERIFIER', 'terra')
    assert SolVSettings.from_env().verifier == 'terra'
    monkeypatch.setenv('SOL_V_VERIFIER', 'mini')
    with pytest.raises(ValueError):
        SolVSettings.from_env()
    monkeypatch.delenv('SOL_V_VERIFIER')
    monkeypatch.setenv('GENERATION_POLICY', 'e2-v3')
    with pytest.raises(ValueError):
        SolVSettings.from_env()


def test_external_processing_stays_disabled(monkeypatch):
    with pytest.raises(ValueError, match='not authorized'):
        create_sol_v_app(object(), settings=settings(), store=Store())
    with pytest.raises(ValueError, match='labelled synthetic'):
        create_sol_v_app(settings=settings(), store=Store(), model=ScriptedDemoModel())
    with pytest.raises(ValueError):
        settings(external_processing_allowed=True)
    monkeypatch.setenv('EXTERNAL_PROCESSING_ALLOWED', 'true')
    with pytest.raises(ValueError, match='disabled'):
        create_sol_v_app()
    assert post(None).status_code == 503


def test_deadlines_fit_together():
    """Two calls, then the service limit, then the backend cap, then the UI timeout."""
    app = create_sol_v_app(settings=settings(), store=Store())
    with TestClient(app, base_url='http://127.0.0.1'):
        limit = app.state.generation_runner.timeout_s
    assert 2 * pipeline.CALL_SECONDS == limit == 50 < 120 < UiSettings(artifact_mode='experimental').article_timeout_s


# Provider adapter over a mock transport

def adapter_result(request, **changes):
    sent = []
    body = {'id': 'resp_mock', 'object': 'response', 'created_at': 0, 'status': 'completed',
            'model': wire_parameters(request)['model'], 'service_tier': 'default', 'parallel_tool_calls': False,
            'tool_choice': 'none', 'tools': [], 'usage': {
                'input_tokens': 900, 'output_tokens': 700, 'total_tokens': 1600,
                'input_tokens_details': {'cached_tokens': 100, 'cache_write_tokens': 50},
                'output_tokens_details': {'reasoning_tokens': 300}},
            'output': [{'type': 'reasoning', 'id': 'rs', 'summary': []},
                       {'type': 'message', 'id': 'm', 'role': 'assistant', 'status': 'completed',
                        'content': [{'type': 'output_text', 'text': '{}', 'annotations': []}]}], **changes}

    def respond(http_request):
        sent.append(json.loads(http_request.content))
        status = changes.get('http_status')
        return httpx.Response(status, json={'error': {'message': 'x'}}) if status else httpx.Response(200, json=body)
    with httpx.Client(transport=httpx.MockTransport(respond), trust_env=False) as http:
        sdk = openai.OpenAI(api_key='offline-test-key', base_url='https://offline.invalid/v1', http_client=http)
        try:
            return sent, SolVAdapter(sdk).generate(request, 3)
        except Exception as exc:
            return sent, exc


@pytest.mark.parametrize('stage', ['e2-v4', SOL, TERRA])
def test_adapter_sends_the_exact_request_once_and_reads_usage(stage):
    request = base() if stage == 'e2-v4' else replace(verification_request(base(), SPANS, 'sol'), policy_version=stage)
    sent, result = adapter_result(request)
    assert sent == [wire_parameters(request)]
    assert result.usage == DetailedUsage(900, 700, 300, 100, 50) and result.model_id == sent[0]['model']


@pytest.mark.parametrize('changes,error', [
    ({'model': MODEL_ID}, InvalidModelOutput), ({'model': 'gpt-6.1-terra'}, InvalidModelOutput),
    ({'model': None}, InvalidModelOutput), ({'http_status': 500}, ModelUnavailable),
    ({'http_status': 429}, ModelUnavailable)])
def test_adapter_failures_are_sent_once(changes, error):
    sent, result = adapter_result(base(), **changes)
    assert type(result) is error and len(sent) == 1


def test_adapter_reports_cut_output():
    _, result = adapter_result(base(), status='incomplete')
    assert result.status == 'incomplete' and result.usage.reasoning_tokens == 300


def test_log_has_token_details_and_no_text(caplog):
    caplog.set_level(logging.INFO)
    usage = DetailedUsage(900, 700, 300, 100, 50)
    assert post(Script(generated(), complete(report(), usage))).status_code == 200
    text = '\n'.join(record.getMessage() for record in caplog.records if record.name.startswith('app.'))
    assert f'stage={SOL} reasoning_tokens=300 cached_tokens=100 cache_write_tokens=50' in text
    assert 'output_tokens=700' in text and 'Harborline' not in text and 'Northfield' not in text


# Known limits: a wrong but well-formed report is not detected locally

def test_false_acceptance_remains_possible():
    """The verifier hides a fact in a 'nonfactual' span, or supports a claim with a related quotation."""
    def hidden(r):
        r['spans'][4].update(kind='nonfactual', proposals=[])
    related = premise('supported', claim='Harborline owns many distribution centers', evidence=[2])
    assert check(edited(hidden)) == [] and check(edited(related)) == []


def test_false_rejection_remains_possible():
    """A paraphrase without a shared word, and a proposal wrongly listed as an unsupported claim."""
    paraphrase = set_claim(claim='Northfield helps clients anticipate needs')
    misfiled = premise('unsupported', claim='Harborline could discuss a pilot')
    assert check(edited(paraphrase)) == ['evidence_unrelated']
    assert check(edited(misfiled)) == ['claim_unsupported']

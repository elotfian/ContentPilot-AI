"""E2-v5-Sol with scripted models, a mock transport and fictional sources. No provider calls.

These tests prove the request, the call flow and the existing checks. They say nothing
about whether the revised prompt writes better or better-grounded articles.
"""
from datetime import datetime, timedelta, timezone
import hashlib
import json
import logging
from uuid import uuid4

import httpx
import openai
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.domain import Context, Page, SourceDocument
from app.e2_v5_sol import policy
from app.e2_v5_sol.policy import INSTRUCTIONS_V5, POLICY, build_v5_request, precheck_size, wire_parameters
from app.e2_v5_sol.service import E2V5SolAdapter, E2V5SolService, E2V5SolSettings, create_e2_v5_sol_app
from app.model import (INSTRUCTIONS_V4, MAX_INPUT_TOKENS, MODEL_ID, SCHEMA_V3, InvalidModelOutput, ModelInputLimit,
                       ModelRequest, ModelResult, ModelTimeout, ModelUnavailable, build_request, response_parameters)
from app.sol_v.service import DetailedUsage
from app.synthetic_demo import ARTICLE, RECEIVER_TEXT, SENDER_TEXT, TOPIC, ScriptedDemoModel
from ui.settings import UiSettings

V4_PROMPT_SHA256 = '00cf7c6dde0f9cec1fd36342ad74defb326d610a63ddb68cb9b340fe3ca05e07'
V5_PROMPT_SHA256 = hashlib.sha256(INSTRUCTIONS_V5.encode()).hexdigest()
SOL_OVERRIDES = {'model': 'gpt-6.2-sol', 'reasoning': {'effort': 'low'}, 'service_tier': 'default'}


def sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True).encode()).hexdigest()


def context(sender=SENDER_TEXT):
    now = datetime.now(timezone.utc)
    return Context(uuid4(), 'test', SourceDocument('sender', (Page(1, sender),), 'a' * 64, 'synthetic'),
                   SourceDocument('receiver', (Page(1, RECEIVER_TEXT),), 'b' * 64, 'synthetic'),
                   now, now + timedelta(days=1))


def request(topic=TOPIC, **kwargs):
    return build_v5_request(context(**kwargs), topic)


def complete(value, usage=None):
    return ModelResult('complete', value if isinstance(value, str) else json.dumps(value), usage)


def generated(**changes):
    return complete({'status': 'article', 'article': {**ARTICLE, **changes}, 'reason_code': None})


def rejected(reason='essential_premise_unsupported'):
    return complete({'status': 'unsupported_topic', 'article': None, 'reason_code': reason})


class Script:
    def __init__(self, *responses, seconds=0):
        self.responses, self.seconds, self.requests, self.timeouts, self.now = list(responses), seconds, [], [], 0

    def generate(self, request, timeout_s):
        self.now += self.seconds
        self.requests.append(request)
        self.timeouts.append(timeout_s)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


# Prompt

def paragraphs(text):
    return text.split('\n')


def test_frozen_prompts_are_unchanged():
    assert hashlib.sha256(INSTRUCTIONS_V4.encode()).hexdigest() == V4_PROMPT_SHA256 != V5_PROMPT_SHA256


def test_role_and_rejection_rules_are_kept_verbatim():
    assert paragraphs(INSTRUCTIONS_V5)[0] == paragraphs(INSTRUCTIONS_V4)[0]
    assert len(paragraphs(INSTRUCTIONS_V5)) == 4


@pytest.mark.parametrize('sentence', [
    'Use only explicitly supported facts from the original role/page evidence.', 'The topic is not evidence.',
    'Never invent needs, capabilities, customer history, partnerships, statistics, outcomes or guarantees.',
    'Avoid general factual claims not established by the sources.',
    'Future proposals must be conditional, relevant and compatible with documented capability and receiver context; '
    'separately ground every factual premise.',
    'Do not imply a known relationship.', 'Do not mention documents or evidence rules in the copy.',
    'never imply that the receiver has an unstated problem, need, process, data set or target.',
    'retaining every source qualifier', 'Do not present plausible business reasoning as an established company or '
    'industry fact.', 'Persuasion never overrides grounding.',
    'Write headline 1–10 words; lead 30–50 words (aim 40); body exactly 3 paragraphs, 180–250 words total '
    '(aim 210–225); call_to_action 1–15 words.',
    'Return only the specified envelope. No tools or external sources.'])
def test_grounding_and_format_rules_are_kept(sentence):
    assert sentence.lower() in INSTRUCTIONS_V4.lower() and sentence in INSTRUCTIONS_V5


@pytest.mark.parametrize('principle', [
    'State documented facts confidently and directly', 'attribution, organisational scope, qualifiers, dates',
    "cite the sender's documented credentials and achievements",
    "Explain why the sender's documented services matter to a company like the receiver",
    'Present potential business benefits clearly as objectives or opportunities, never as promised or proven outcomes',
    'Do not assume how the receiver operates internally, which assets or inventory it owns or controls, or who makes '
    'specific decisions, unless the evidence states it',
    'Keep documented facts, proposed applications and potential benefits distinct',
    'do not hedge supported facts', 'use conditional language for proposals, uncertain circumstances and potential '
    'outcomes', 'not an account of a discovery meeting',
    'invite a specific, commercially relevant next step with the sender; do not imply an existing relationship or '
    'commitment'])
def test_the_ten_editorial_principles_are_present(principle):
    assert principle in INSTRUCTIONS_V5


def test_prompt_names_no_company_or_development_topic():
    lowered = INSTRUCTIONS_V5.lower()
    for word in ('acme6', 'qzt', 'northfield', 'harborline', 'supply chain', 'logistics', 'inventory planning'):
        assert word not in lowered


# Request

def test_only_the_instructions_differ_from_e2_v4_sol():
    v5 = wire_parameters(request())
    v4_sol = {**response_parameters(ModelRequest(v5['input'], 'e2-v4')), **SOL_OVERRIDES}
    assert {k for k in v5.keys() | v4_sol.keys() if v5.get(k) != v4_sol.get(k)} == {'instructions'}
    assert v5['instructions'] == INSTRUCTIONS_V5 and v4_sol['instructions'] == INSTRUCTIONS_V4
    assert v5['text']['format'] == {'type': 'json_schema', 'name': 'grounded_newsletter_v3', 'strict': True,
                                    'schema': SCHEMA_V3}
    assert (v5['max_output_tokens'], v5['store'], v5['tools'], v5['tool_choice'], v5['truncation']) == (
        2_000, False, [], 'none', 'disabled')
    assert {k: v5[k] for k in SOL_OVERRIDES} == SOL_OVERRIDES and MAX_INPUT_TOKENS == 32_000


def test_evidence_and_topic_are_the_e2_v4_ones():
    c = context()
    assert build_v5_request(c, TOPIC).data == build_request(c, TOPIC, policy_version='e2-v4').data
    assert build_v5_request(c, TOPIC).policy_version == POLICY


def test_parameters_are_fresh_copies():
    first = wire_parameters(request())
    first['text']['format']['schema']['required'].append('x')
    first['reasoning']['effort'] = 'high'
    assert wire_parameters(request())['text']['format']['schema'] == SCHEMA_V3
    assert policy.OVERRIDES['reasoning'] == {'effort': 'low'}


@pytest.mark.parametrize('version', ['e2-v4', 'e2-v3', 'e2-v1', 'e2-v4-sol-v'])
def test_other_policies_are_refused(version):
    with pytest.raises(ValueError):
        wire_parameters(ModelRequest(request().data, version))
    with pytest.raises(ValueError):
        response_parameters(ModelRequest(request().data, POLICY))  # the frozen module does not know it


def test_input_limit_is_checked_on_the_v5_request():
    def size(n):
        return precheck_size(ModelRequest(build_request(context(sender='x' * n), TOPIC, policy_version='e2-v4').data,
                                          POLICY))
    fits = MAX_INPUT_TOKENS - size(1) + 1
    assert size(fits) == MAX_INPUT_TOKENS and precheck_size(request(sender='x' * fits)) == MAX_INPUT_TOKENS
    with pytest.raises(ModelInputLimit):  # the v5 prompt is longer, so v5 is checked, not only the v4 precheck
        request(sender='x' * (fits + 1))


def test_static_request_fingerprint_is_stable():
    assert sha(wire_parameters(ModelRequest('{}', POLICY))) == sha(wire_parameters(ModelRequest('{}', POLICY)))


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
    return E2V5SolSettings(app_mode='test', app_scope='test', **changes)


def post(model, store=None, topic=TOPIC):
    store = store or Store()
    app = create_e2_v5_sol_app(settings=settings(), store=store, model=model)
    with TestClient(app, base_url='http://127.0.0.1') as client:
        return client.post('/articles', json={'context_id': str(store.context.id), 'prompt': topic})


def test_http_success_with_exactly_one_call():
    model = Script(generated())
    response = post(model)
    assert (response.status_code, response.json()) == (200, ARTICLE)
    assert response.headers['X-Artifact-Mode'] == 'experimental' and response.headers['Cache-Control'] == 'no-store'
    assert [r.policy_version for r in model.requests] == [POLICY] and model.timeouts == [25.0]
    assert wire_parameters(model.requests[0])['instructions'] == INSTRUCTIONS_V5


@pytest.mark.parametrize('answer,status,code', [
    (rejected(), 422, 'UNSUPPORTED_TOPIC'), (rejected('unsafe_or_irrelevant_request'), 422, 'UNSUPPORTED_TOPIC'),
    (generated(lead='short'), 502, 'INVALID_MODEL_OUTPUT'),
    (generated(body=ARTICLE['body'][:2]), 502, 'INVALID_MODEL_OUTPUT'),
    (generated(headline='<b>Bold</b> claim'), 502, 'INVALID_MODEL_OUTPUT'),
    (complete('{"status":"article","status":"article"}'), 502, 'INVALID_MODEL_OUTPUT'),
    (complete({'status': 'article', 'article': None, 'reason_code': None}), 502, 'INVALID_MODEL_OUTPUT'),
    (ModelResult('refused'), 502, 'INVALID_MODEL_OUTPUT'), (ModelResult('incomplete'), 502, 'INVALID_MODEL_OUTPUT'),
    (ModelTimeout('private'), 504, 'UPSTREAM_TIMEOUT'), (ModelUnavailable('private'), 503, 'MODEL_UNAVAILABLE')])
def test_http_errors_are_the_existing_ones_after_one_call(answer, status, code):
    model = Script(answer)
    response = post(model)
    assert response.status_code == status and response.json()['error']['code'] == code
    assert len(model.requests) == 1 and 'private' not in response.text
    assert set(response.json()['error']) == {'code', 'message', 'request_id'}


@pytest.mark.parametrize('seconds,deadline', [(25, 1000), (5, 4)])
def test_late_answer_is_not_returned(seconds, deadline):
    store, model = Store(), Script(generated(), seconds=seconds)
    service = E2V5SolService(store, model, 'test', monotonic=lambda: model.now)
    with pytest.raises(ModelTimeout):
        service.generate(store.context.id, TOPIC, deadline)
    assert len(model.requests) == 1 and model.timeouts == [min(25.0, deadline)]


def test_unknown_context_makes_no_call():
    store, model = Store(), Script(generated())
    app = create_e2_v5_sol_app(settings=settings(), store=store, model=model)
    with TestClient(app, base_url='http://127.0.0.1') as client:
        response = client.post('/articles', json={'context_id': str(uuid4()), 'prompt': TOPIC})
    assert response.status_code == 404 and model.requests == []


def test_context_deleted_during_inference():
    store = Store()

    class Deleting(Script):
        def generate(self, request, timeout_s):
            store.context = None
            return super().generate(request, timeout_s)
    context_id, model = str(store.context.id), Deleting(generated())
    with TestClient(create_e2_v5_sol_app(settings=settings(), store=store, model=model),
                    base_url='http://127.0.0.1') as client:
        response = client.post('/articles', json={'context_id': context_id, 'prompt': TOPIC})
    assert response.status_code == 404 and len(model.requests) == 1


def test_selection_is_explicit(monkeypatch):
    for name in ('APP_MODE', 'APP_SCOPE', 'CONTEXT_TTL_SECONDS', 'EXTERNAL_PROCESSING_ALLOWED'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('GENERATION_POLICY', POLICY)
    assert E2V5SolSettings.from_env().artifact_mode == 'experimental'
    with pytest.raises(ValueError):
        Settings.from_env()  # the default and experimental factories do not accept this policy
    from app.sol_v.service import SolVSettings
    with pytest.raises(ValueError):
        SolVSettings.from_env()
    for other in ('e2-v1', 'e2-v3', 'e3-v2', 'e2-v4-sol-v'):
        monkeypatch.setenv('GENERATION_POLICY', other)
        with pytest.raises(ValueError):
            E2V5SolSettings.from_env()
    monkeypatch.delenv('GENERATION_POLICY')
    with pytest.raises(ValueError):
        E2V5SolSettings.from_env()  # never selected by default


def test_default_configuration_is_unchanged():
    assert Settings().generation_policy == 'e2-v1' and MODEL_ID == 'gpt-5.4-mini-2026-03-17'


def test_external_processing_stays_disabled(monkeypatch):
    with pytest.raises(ValueError, match='not authorized'):
        create_e2_v5_sol_app(object(), settings=settings(), store=Store())
    with pytest.raises(ValueError, match='labelled synthetic'):
        create_e2_v5_sol_app(settings=settings(), store=Store(), model=ScriptedDemoModel())
    with pytest.raises(ValueError):
        settings(external_processing_allowed=True)
    monkeypatch.setenv('EXTERNAL_PROCESSING_ALLOWED', 'true')
    with pytest.raises(ValueError, match='disabled'):
        create_e2_v5_sol_app()
    assert post(None).status_code == 503


def test_deadlines_fit_together():
    app = create_e2_v5_sol_app(settings=settings(), store=Store())
    with TestClient(app, base_url='http://127.0.0.1'):
        limit = app.state.generation_runner.timeout_s
    assert policy.CALL_SECONDS == limit == 25 < 120 < UiSettings(artifact_mode='experimental').article_timeout_s


def test_log_has_counts_and_no_text(caplog):
    caplog.set_level(logging.INFO)
    model = Script(complete(json.loads(generated().payload), DetailedUsage(900, 700, 300, 100, 50)))
    assert post(model).status_code == 200
    text = '\n'.join(record.getMessage() for record in caplog.records if record.name.startswith('app.'))
    assert f'stage={POLICY} reasoning_tokens=300 cached_tokens=100 cache_write_tokens=50' in text
    assert ARTICLE['lead'] not in text and SENDER_TEXT[:40] not in text and 'Write a persuasive' not in text


# Provider adapter over a mock transport

def adapter_result(req, **changes):
    sent = []
    body = {'id': 'resp_mock', 'object': 'response', 'created_at': 0, 'status': 'completed', 'model': 'gpt-6.2-sol',
            'service_tier': 'default', 'parallel_tool_calls': False, 'tool_choice': 'none', 'tools': [], 'usage': {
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
            return sent, E2V5SolAdapter(sdk).generate(req, 3)
        except Exception as exc:
            return sent, exc


def test_adapter_sends_the_exact_request_once_and_reads_usage():
    sent, result = adapter_result(request())
    assert sent == [wire_parameters(request())]
    assert result.usage == DetailedUsage(900, 700, 300, 100, 50) and result.model_id == 'gpt-6.2-sol'


def test_adapter_accepts_a_dated_name_only():
    assert adapter_result(request(), model='gpt-6.2-sol-2026-11-01')[1].model_id == 'gpt-6.2-sol-2026-11-01'


@pytest.mark.parametrize('changes,error', [
    ({'model': MODEL_ID}, InvalidModelOutput), ({'model': 'gpt-6.1-terra'}, InvalidModelOutput),
    ({'model': 'gpt-6.2-sol-healthcare'}, InvalidModelOutput), ({'model': None}, InvalidModelOutput),
    ({'http_status': 500}, ModelUnavailable), ({'http_status': 429}, ModelUnavailable)])
def test_adapter_failures_are_sent_once(changes, error):
    sent, result = adapter_result(request(), **changes)
    assert type(result) is error and len(sent) == 1


def test_adapter_reports_cut_output():
    _, result = adapter_result(request(), status='incomplete')
    assert result.status == 'incomplete' and result.usage.reasoning_tokens == 300

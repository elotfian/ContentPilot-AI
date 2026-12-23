"""E3-v2 policy with scripted models and fictional sources. No provider calls.

These tests prove local rules only. They say nothing about how well a real model
writes or audits; the last section records what the local rules cannot detect.
"""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import hashlib
import json
from uuid import uuid4

import pytest

from app import e3_v2
from app.article import Article
from app.domain import Context, Page, SourceDocument
from app.e3_v2 import (INITIAL, REPAIR, VERIFY, build_spans, check_audit, inspect_candidate, repair_feedback,
                       run_e3_v2, verification_request)
from app.model import (INSTRUCTIONS_V3, MAX_OUTPUT_BYTES, InvalidModelOutput, ModelInputLimit, ModelRequest,
                       ModelResult, ModelTimeout, ModelUnavailable, UnsupportedTopic, build_request,
                       response_parameters)
from app.synthetic_demo import ARTICLE, RECEIVER_TEXT, SENDER_TEXT, TOPIC

REJECTIONS = ['essential_premise_unsupported', 'unsafe_or_irrelevant_request']
SENDER_QUOTE = 'Northfield provides inventory planning and demand forecasting services.'
RECEIVER_QUOTE = 'Harborline operates distribution centers'
MARKER = 'PRIVATE-CANDIDATE-MARKER'


@pytest.fixture
def base():
    return request_for()


def request_for(sender=SENDER_TEXT, receiver=RECEIVER_TEXT, topic=TOPIC):
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    context = Context(uuid4(), 'test',
                      SourceDocument('sender', (Page(1, sender),), 'a' * 64, 'synthetic'),
                      SourceDocument('receiver', (Page(1, receiver),), 'b' * 64, 'synthetic'),
                      now, now + timedelta(days=1))
    return build_request(context, topic, policy_version=INITIAL)


def complete(value):
    return ModelResult('complete', value if isinstance(value, str) else json.dumps(value))


def candidate(**changes):
    return complete({'status': 'article', 'article': {**ARTICLE, **changes}, 'reason_code': None})


def short(**changes):
    return candidate(body=['Short paragraph here.'] * 3, **changes)


def topic_rejected(reason=REJECTIONS[0]):
    return complete({'status': 'unsupported_topic', 'article': None, 'reason_code': reason})


def ref(role='sender', quote=None, page=1):
    return {'role': role, 'page_number': page,
            'excerpt': quote or (SENDER_QUOTE if role == 'sender' else RECEIVER_QUOTE)}


def fact(excerpt, *roles, status='supported'):
    return {'claim': 'Documented fact.', 'excerpt': excerpt, 'status': status,
            'evidence': [ref(role) for role in roles]}


def proposal(excerpt, status='compatible'):
    return {'excerpt': excerpt, 'status': status, 'evidence': [ref('sender'), ref('receiver')]}


SPANS = build_spans(Article.model_validate(ARTICLE))


def audit(**changes):
    """A complete accepting report for ARTICLE."""
    units = [{'id': span.id, 'kind': 'content', 'facts': [], 'proposals': [proposal(span.text)]} for span in SPANS]
    units[1].update(facts=[fact(SPANS[1].text, 'receiver')], proposals=[])
    units[2].update(facts=[fact(SPANS[2].text, 'sender')], proposals=[])
    units[-1].update(kind='nonclaim', proposals=[])
    return {'topic_status': 'eligible', 'units': units, 'roles_ok': True, 'topic_relevant': True, **changes}


def rejected_audit(**changes):
    return {'topic_status': REJECTIONS[0], 'units': [], 'roles_ok': False, 'topic_relevant': False, **changes}


def check(base, report):
    return check_audit(report if isinstance(report, ModelResult) else complete(report), base, SPANS)


class Script:
    """Scripted model. `seconds` is how much time each call takes."""
    def __init__(self, *responses, seconds=0):
        self.responses = list(responses)
        self.seconds = seconds if isinstance(seconds, list) else [seconds] * len(responses)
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


def run(base, model, deadline=120):
    return run_e3_v2(base, model, deadline, monotonic=lambda: model.now)


# Wire requests

def test_verifier_request_settings(base):
    request = verification_request(base, SPANS)
    params, parent = response_parameters(request), response_parameters(base)
    assert params['text']['format'] == {'type': 'json_schema', 'name': 'evidence_audit_v2', 'strict': True,
                                        'schema': e3_v2.AUDIT_SCHEMA}
    assert params['instructions'].startswith('Audit, do not write an article.')
    for changed in (params, parent):
        for key in ('instructions', 'text', 'input'):
            del changed[key]
    assert params == parent
    assert json.loads(request.data) == {**json.loads(base.data), 'candidate': {
        'spans': [{'id': s.id, 'field': s.field, 'text': s.text} for s in SPANS]}}


def test_repair_request_changes_instructions_only(base):
    repair, parent = response_parameters(ModelRequest(base.data, REPAIR)), response_parameters(base)
    assert repair.pop('instructions').startswith(INSTRUCTIONS_V3 + '\nThis is the single regeneration attempt.')
    del parent['instructions']
    assert repair == parent


@pytest.mark.parametrize('text,expected', [
    (e3_v2.VERIFY_INSTRUCTIONS, '0df79e67e435405ebd7a0db889ff7d540d64536139c7d247e20cbc251b2eeb14'),
    (e3_v2.REPAIR_INSTRUCTIONS, 'c0bb94e226de554dc85a8dd2c973de351baac49a20ff1bc8a06a31894a0dd15d')])
def test_prompt_hashes(text, expected):
    """Pinned after a byte comparison with the approved D1 text."""
    assert hashlib.sha256(text.encode()).hexdigest() == expected


def test_provider_schema_is_strict_and_isolated(base):
    def walk(node):
        if node.get('type') == 'object':
            assert node['additionalProperties'] is False and node['required'] == list(node['properties'])
            for child in node['properties'].values():
                walk(child)
        elif node.get('type') == 'array':
            walk(node['items'])
    walk(e3_v2.AUDIT_SCHEMA)
    first = response_parameters(ModelRequest(base.data, VERIFY))
    first['text']['format']['schema']['properties'].clear()
    assert response_parameters(ModelRequest(base.data, VERIFY))['text']['format']['schema'] == e3_v2.AUDIT_SCHEMA


def test_unknown_stage_rejected(base):
    with pytest.raises(ValueError, match='Unknown E3-v2 stage'):
        e3_v2.e3_v2_parameters(ModelRequest(base.data, 'e3-verify-v1'))


# Spans

def with_headline(text):
    return Article.model_validate({**ARTICLE, 'headline': text})


def headline_spans(text):
    return [span.text for span in build_spans(with_headline(text)) if span.field == 'headline']


@pytest.mark.parametrize('headline,expected', [
    ('No final period', ['No final period']),
    ('One. Two! Three? Four', ['One.', 'Two!', 'Three?', 'Four']),
    ('Save 3.5 percent in 2.0 trials', ['Save 3.5 percent in 2.0 trials']),
    ('Meet Acme Inc. in Ghent', ['Meet Acme Inc.', 'in Ghent']),   # over-split, still complete
    ('First.Second stays joined', ['First.Second stays joined']),  # under-split, still complete
    ('Wait... what next', ['Wait...', 'what next']),
    ('He said "yes." Then left', ['He said "yes." Then left']),
    ('Café déjà vu. 界面 \U0001d4b3x', ['Café déjà vu.', '界面 \U0001d4b3x'])])
def test_span_splitting(headline, expected):
    assert headline_spans(headline) == expected


@pytest.mark.parametrize('headline', ['Plain', 'One. Two! Three? Four', 'Café. \U0001d4b3x. End.'])
def test_spans_cover_every_character(headline):
    article = with_headline(headline)
    spans, fields = build_spans(article), e3_v2.article_fields(article)
    assert [span.id for span in spans] == list(range(len(spans)))
    assert [name for name, _ in fields] == ['headline', 'lead', 'body[0]', 'body[1]', 'body[2]', 'call_to_action']
    assert list(dict.fromkeys(span.field for span in spans)) == [name for name, _ in fields]
    for name, text in fields:
        own = [span for span in spans if span.field == name]
        assert all(text[span.start:span.end] == span.text for span in own)
        covered = [index for span in own for index in range(span.start, span.end)]
        assert len(covered) == len(set(covered))
        assert all(text[index] == ' ' for index in set(range(len(text))) - set(covered))


def test_spans_use_normalized_text():
    assert headline_spans('Café   one.   Two') == ['Café one.', 'Two']


def test_span_limit():
    def article(single_word_sentences):
        words = ['w.'] * single_word_sentences + ['w'] * (180 - single_word_sentences)
        return Article.model_validate({**ARTICLE, 'lead': 'word ' * 30, 'headline': 'Pilot',
                                       'body': [' '.join(words), 'x', 'y'], 'call_to_action': 'Talk'})
    # Besides the first paragraph: headline, lead, two paragraphs and the call to action.
    assert len(build_spans(article(114))) == e3_v2.MAX_SPANS
    with pytest.raises(InvalidModelOutput, match='too many spans'):
        build_spans(article(115))


def test_too_many_spans_stop_before_verification(base):
    model = Script(candidate(body=['w. ' * 180, 'x', 'y']))
    with pytest.raises(InvalidModelOutput, match='too many spans'):
        run(base, model)
    assert model.stages == [INITIAL]


# Audit: acceptance and negative judgments

def test_complete_report_accepted(base):
    assert check(base, audit()) == []


def test_unit_order_does_not_matter(base):
    assert check(base, audit(units=audit()['units'][::-1])) == []


def changed(index, **changes):
    report = audit()
    report['units'][index].update(changes)
    return report


@pytest.mark.parametrize('status', ['unsupported', 'contradicted', 'unclear'])
def test_negative_fact_is_repairable(base, status):
    text = SPANS[0].text
    assert check(base, changed(0, facts=[fact(text, 'sender', status=status)])) == ['non_supported_fact']


@pytest.mark.parametrize('status', ['unsupported', 'unclear'])
def test_negative_fact_needs_no_reference(base, status):
    assert check(base, changed(0, facts=[fact(SPANS[0].text, status=status)])) == ['non_supported_fact']


@pytest.mark.parametrize('status,code', [
    ('modality_failed', 'proposal_modality'), ('capability_failed', 'proposal_capability'),
    ('relevance_failed', 'proposal_relevance'), ('unclear', 'proposal_unclear')])
def test_negative_proposal_is_repairable(base, status, code):
    item = {**proposal(SPANS[0].text, status), 'evidence': []}
    assert check(base, changed(0, proposals=[item])) == [code]


@pytest.mark.parametrize('flag', ['roles_ok', 'topic_relevant'])
def test_failed_flag_is_repairable(base, flag):
    assert check(base, audit(**{flag: False})) == [flag + '_failed']


@pytest.mark.parametrize('index', [1, 2])
def test_supported_facts_needed_from_both_roles(base, index):
    # The proposals still cite both companies; that does not count as factual support.
    report = changed(index, facts=[], proposals=[proposal(SPANS[index].text)])
    assert check(base, report) == ['insufficient_role_evidence']


def test_hidden_premise_in_compatible_proposal_blocks_acceptance(base):
    """A conditional sentence may still assert a fact, which is judged separately."""
    span = SPANS[3]
    report = changed(3, facts=[{**fact(span.text, status='unsupported'), 'claim': 'A partnership exists.'}])
    assert report['units'][3]['proposals'][0]['status'] == 'compatible'
    assert check(base, report) == ['non_supported_fact']


def test_all_negative_codes_collected_and_sorted(base):
    report = audit(roles_ok=False, topic_relevant=False)
    for unit in report['units'][1:3]:
        for item in unit['facts']:
            item['status'] = 'unclear'
    report['units'][0]['proposals'] = [proposal(SPANS[0].text, status) for status in e3_v2.PROPOSAL_CODES]
    issues = check(base, report)
    assert issues == sorted(e3_v2.SEMANTIC_CODES)


# Audit: malformed or incomplete reports are never repaired

def remove_key(report, key):
    del report[key]


def set_units(report, units):
    report['units'] = units


SPAN_DEFECTS = {
    'missing_headline': lambda r: r['units'].pop(0),
    'missing_last': lambda r: r['units'].pop(),
    'no_units': lambda r: r['units'].clear(),
    'duplicate': lambda r: r['units'].append(deepcopy(r['units'][0])),
    'duplicate_replaces_missing': lambda r: r['units'].__setitem__(1, deepcopy(r['units'][0])),
    'unexpected': lambda r: r['units'][0].update(id=len(SPANS)),
    'negative': lambda r: r['units'][0].update(id=-1),
    'bool_false_for_zero': lambda r: r['units'][0].update(id=False),
    'bool_true_for_one': lambda r: r['units'][1].update(id=True),
    'float': lambda r: r['units'][0].update(id=0.0),
    'string': lambda r: r['units'][0].update(id='0'),
    'null': lambda r: r['units'][0].update(id=None),
    'list': lambda r: r['units'][0].update(id=[0]),
}

STRUCTURE_DEFECTS = {
    **{f'missing_{key}': lambda r, key=key: remove_key(r, key) for key in audit()},
    'extra_key': lambda r: r.update(note='x'),
    'unknown_status': lambda r: r.update(topic_status='ok'),
    'status_list': lambda r: r.update(topic_status=['eligible']),
    'status_null': lambda r: r.update(topic_status=None),
    'flag_integer': lambda r: r.update(roles_ok=1),
    'flag_string': lambda r: r.update(topic_relevant='true'),
    'units_object': lambda r: r.update(units={}),
    'unit_not_object': lambda r: r['units'].__setitem__(0, 'x'),
    'unit_extra_key': lambda r: r['units'][0].update(note='x'),
    'unit_missing_key': lambda r: r['units'][0].pop('facts'),
    'unknown_kind': lambda r: r['units'][0].update(kind='other'),
    'kind_object': lambda r: r['units'][0].update(kind={}),
    'content_without_items': lambda r: r['units'][0].update(proposals=[]),
    'nonclaim_with_fact': lambda r: r['units'][1].update(kind='nonclaim'),
    'nonclaim_with_proposal': lambda r: r['units'][0].update(kind='nonclaim'),
    'facts_null': lambda r: r['units'][0].update(facts=None),
    'proposals_object': lambda r: r['units'][0].update(proposals={}),
    'fact_not_object': lambda r: r['units'][1].update(facts=[None]),
    'proposal_not_object': lambda r: r['units'][0].update(proposals=[[]]),
}

FACT_DEFECTS = {
    'extra_key': lambda f: f.update(note='x'),
    'missing_key': lambda f: f.pop('claim'),
    'blank_claim': lambda f: f.update(claim=' '),
    'claim_number': lambda f: f.update(claim=1),
    'claim_too_long': lambda f: f.update(claim='x' * 4001),
    'blank_excerpt': lambda f: f.update(excerpt=' '),
    'excerpt_from_other_span': lambda f: f.update(excerpt=SPANS[2].text),
    'excerpt_paraphrased': lambda f: f.update(excerpt=f['excerpt'].replace('operates', 'runs')),
    'unknown_status': lambda f: f.update(status='compatible'),
    'status_boolean': lambda f: f.update(status=True),
    'supported_without_reference': lambda f: f.update(evidence=[]),
    'contradicted_without_reference': lambda f: f.update(status='contradicted', evidence=[]),
    'evidence_object': lambda f: f.update(evidence={}),
    'too_many_references': lambda f: f.update(evidence=[ref('receiver')] * 7),
}

REFERENCE_DEFECTS = {
    'extra_key': lambda r: r.update(note='x'),
    'missing_key': lambda r: r.pop('role'),
    'unknown_role': lambda r: r.update(role='partner'),
    'role_list': lambda r: r.update(role=['receiver']),
    'wrong_role': lambda r: r.update(role='sender'),
    'wrong_page': lambda r: r.update(page_number=2),
    'page_zero': lambda r: r.update(page_number=0),
    'page_boolean': lambda r: r.update(page_number=True),
    'page_float': lambda r: r.update(page_number=1.0),
    'page_string': lambda r: r.update(page_number='1'),
    'not_verbatim': lambda r: r.update(excerpt='Harborline runs distribution centers'),
    'other_case': lambda r: r.update(excerpt='harborline operates distribution centers'),
    'blank': lambda r: r.update(excerpt='  '),
    'one_character': lambda r: r.update(excerpt='H'),
    'one_word': lambda r: r.update(excerpt='distribution'),
    'too_few_letters': lambda r: r.update(excerpt='s and m'),
}


def assert_invalid(base, report):
    with pytest.raises(InvalidModelOutput):
        check(base, report)


@pytest.mark.parametrize('defects,name', [
    *[(SPAN_DEFECTS, name) for name in SPAN_DEFECTS], *[(STRUCTURE_DEFECTS, name) for name in STRUCTURE_DEFECTS]])
def test_bad_report_structure(base, defects, name):
    report = audit()
    defects[name](report)
    assert_invalid(base, report)


@pytest.mark.parametrize('name', FACT_DEFECTS)
def test_bad_fact(base, name):
    report = audit()
    FACT_DEFECTS[name](report['units'][1]['facts'][0])
    assert_invalid(base, report)


@pytest.mark.parametrize('target', ['supported', 'unclear', 'proposal', 'negative_proposal'])
@pytest.mark.parametrize('name', REFERENCE_DEFECTS)
def test_bad_reference_is_invalid_for_every_judgment(base, target, name):
    report = audit()
    unit = report['units'][1]
    if 'proposal' in target:
        unit['proposals'] = [proposal(SPANS[1].text, 'unclear' if target == 'negative_proposal' else 'compatible')]
        item = unit['proposals'][0]
    else:
        item = unit['facts'][0]
        item['status'] = target
    REFERENCE_DEFECTS[name](item['evidence'][-1])  # the receiver reference
    assert_invalid(base, report)


@pytest.mark.parametrize('evidence', [[], [ref('sender')], [ref('receiver')], [ref('sender')] * 2])
def test_compatible_proposal_needs_references_from_both_roles(base, evidence):
    assert_invalid(base, changed(0, proposals=[{**proposal(SPANS[0].text), 'evidence': evidence}]))


def test_quote_floor_boundary(base):
    # Both quotes have two words; 'and manag' has exactly eight letters.
    report = audit()
    quote = report['units'][1]['facts'][0]['evidence'][0]
    quote['excerpt'] = 'and manag'
    assert check(base, report) == []
    quote['excerpt'] = 'and mana'
    assert_invalid(base, report)


@pytest.mark.parametrize('raw', [
    '', 'null', '[]', '{', json.dumps(audit())[:-1], json.dumps(audit()) + '{}',
    json.dumps(audit()).replace('true', 'NaN', 1),
    '{"topic_status": "eligible", ' + json.dumps(audit())[1:],
    json.dumps(audit()).replace('"kind": "content"', '"kind": "content", "kind": "content"', 1),
    '[' * 5000])
def test_undecodable_report(base, raw):
    assert_invalid(base, raw)


@pytest.mark.parametrize('result', [
    ModelResult('refused', json.dumps(audit())), ModelResult('incomplete', json.dumps(audit())),
    ModelResult('complete'), ModelResult('complete', audit())])
def test_unfinished_or_untyped_report(base, result):
    assert_invalid(base, result)


def many(facts_per_unit, units, kind='facts'):
    report = audit()
    for unit, span in zip(report['units'][3:3 + units], SPANS[3:]):
        unit[kind] = [fact(span.text, 'sender') if kind == 'facts' else proposal(span.text)] * facts_per_unit
    return report


@pytest.mark.parametrize('kind,already', [('facts', 2), ('proposals', len(SPANS) - 3)])
def test_item_limits(base, kind, already):
    assert check(base, many(12, 1, kind)) == []
    assert_invalid(base, many(13, 1, kind))
    # Aggregate limit of 50 over all units; `already` items exist in the accepting report.
    report = many(12, 3, kind)
    if kind == 'proposals':
        already -= 3
    missing = 50 - already - 36
    item = fact if kind == 'facts' else (lambda text, *_: proposal(text))
    own = 0 if kind == 'facts' else 1
    report['units'][6][kind] = [item(SPANS[6].text, 'sender')] * (missing + own)
    assert sum(len(unit[kind]) for unit in report['units']) == 50
    assert check(base, report) == []
    report['units'][7][kind] = report['units'][7][kind] + [item(SPANS[7].text, 'sender')]
    assert_invalid(base, report)


def test_response_size_limit(base):
    raw = json.dumps(audit())
    assert check(base, raw + ' ' * (MAX_OUTPUT_BYTES - len(raw))) == []
    assert_invalid(base, raw + ' ' * (MAX_OUTPUT_BYTES - len(raw) + 1))


# Topic rejection by the verifier

@pytest.mark.parametrize('reason', REJECTIONS)
@pytest.mark.parametrize('flag', [True, False])
@pytest.mark.parametrize('units', [[], audit()['units'][:2], audit()['units']])
def test_valid_rejection(base, reason, flag, units):
    with pytest.raises(UnsupportedTopic):
        check(base, rejected_audit(topic_status=reason, units=units, roles_ok=flag))


@pytest.mark.parametrize('name', [name for name in STRUCTURE_DEFECTS if name not in ('unknown_status',)])
def test_malformed_rejection_is_invalid(base, name):
    report = audit(topic_status=REJECTIONS[0])
    STRUCTURE_DEFECTS[name](report)
    assert_invalid(base, report)


@pytest.mark.parametrize('name', ['duplicate', 'unexpected', 'bool_false_for_zero', 'string'])
def test_bad_unit_id_in_rejection_is_invalid(base, name):
    report = audit(topic_status=REJECTIONS[1])
    SPAN_DEFECTS[name](report)
    assert_invalid(base, report)


@pytest.mark.parametrize('name', REFERENCE_DEFECTS)
def test_bad_reference_in_rejection_is_invalid(base, name):
    report = audit(topic_status=REJECTIONS[0])
    REFERENCE_DEFECTS[name](report['units'][1]['facts'][0]['evidence'][0])
    assert_invalid(base, report)


# Candidate inspection and repair feedback

def test_valid_candidate():
    article, feedback = inspect_candidate(candidate())
    assert article.model_dump(mode='json') == ARTICLE and feedback is None


@pytest.mark.parametrize('changes,codes', [
    ({'headline': 'word ' * 11}, ['headline_word_count']),
    ({'lead': 'word ' * 29}, ['lead_word_count']), ({'lead': 'word ' * 51}, ['lead_word_count']),
    ({'call_to_action': 'word ' * 16}, ['call_to_action_word_count']),
    ({'body': ['word ' * 60, 'word ' * 60, 'word ' * 59]}, ['body_total_word_count']),
    ({'body': ['word ' * 84, 'word ' * 84, 'word ' * 83]}, ['body_total_word_count']),
    ({'body': ['word ' * 100] * 2}, ['paragraph_count']),
    ({'body': ['word ' * 50] * 4}, ['paragraph_count']),
    ({'body': ['word ' * 200]}, ['paragraph_count']),
    ({'body': ['word'] * 6}, ['body_total_word_count', 'paragraph_count'])])
def test_length_defects_are_repairable(changes, codes):
    article, feedback = inspect_candidate(candidate(**changes))
    assert article is None and feedback['issues'] == codes
    assert set(feedback) == {'issues', 'counts'}
    assert set(feedback['counts']) == {'headline', 'lead', 'body_total', 'call_to_action', 'paragraph_count'}
    body = changes.get('body', ARTICLE['body'])
    assert feedback['counts']['paragraph_count'] == len(body)
    assert feedback['counts']['body_total'] == sum(len(text.split()) for text in body)


@pytest.mark.parametrize('changes', [
    {'body': []}, {'body': ['word'] * 7}, {'body': 'word ' * 200}, {'body': None}, {'body': ['word', None, 'word']},
    {'body': ['word', ' ', 'word']}, {'headline': ''}, {'headline': 1}, {'headline': 'Plan - now'},
    {'headline': 'Plan\nnow'}, {'headline': 'Plan​now'}, {'headline': '<b>Plan</b>'}, {'lead': '**Bold** lead'},
    {'lead': 'x' * 4001}, {'body': ['x' * 3999] * 4}, {'extra': 'x'}])
def test_unsafe_candidates_are_not_repaired(base, changes):
    model = Script(candidate(**changes))
    with pytest.raises(InvalidModelOutput):
        run(base, model)
    assert model.stages == [INITIAL]


@pytest.mark.parametrize('envelope', [
    {'status': 'article', 'article': ARTICLE}, {'status': 'article', 'article': ARTICLE, 'reason_code': REJECTIONS[0]},
    {'status': 'article', 'article': None, 'reason_code': None},
    {'status': 'unsupported_topic', 'article': None, 'reason_code': None},
    {'status': 'unsupported_topic', 'article': ARTICLE, 'reason_code': REJECTIONS[0]},
    {'status': 'unsupported_topic', 'article': None, 'reason_code': 'other'},
    {'status': 'article', 'article': ARTICLE, 'reason_code': None, 'note': ''},
    '{"status": "article", "status": "article", "article": null, "reason_code": null}', '{', '[]'])
def test_bad_envelopes_are_not_repaired(base, envelope):
    model = Script(complete(envelope))
    with pytest.raises(InvalidModelOutput):
        run(base, model)
    assert model.stages == [INITIAL]


def test_feedback_sorted_and_deduplicated():
    assert repair_feedback(['roles_ok_failed', 'non_supported_fact', 'roles_ok_failed']) == {
        'issues': ['non_supported_fact', 'roles_ok_failed']}


COUNTS = {'headline': 1, 'lead': 1, 'body_total': 1, 'call_to_action': 1, 'paragraph_count': 3}


@pytest.mark.parametrize('issues,counts', [
    ([], None), (['made_up'], None), (['lead_word_count'], None), (['roles_ok_failed'], COUNTS),
    (['lead_word_count'], {**COUNTS, 'note': 1}), (['lead_word_count'], {'lead': 1}),
    (['lead_word_count'], {**COUNTS, 'lead': '1'}), (['lead_word_count'], {**COUNTS, 'lead': True})])
def test_feedback_rejects_anything_not_fixed(issues, counts):
    with pytest.raises(ValueError):
        repair_feedback(issues, counts)


# Orchestration

def negative():
    return complete(audit(roles_ok=False))


ACCEPTED = {
    2: (lambda: [candidate(), complete(audit())], [INITIAL, VERIFY]),
    3: (lambda: [short(), candidate(), complete(audit())], [INITIAL, REPAIR, VERIFY]),
    4: (lambda: [candidate(), negative(), candidate(), complete(audit())], [INITIAL, VERIFY, REPAIR, VERIFY]),
}


@pytest.mark.parametrize('calls', ACCEPTED)
def test_accepted_paths(base, calls):
    responses, stages = ACCEPTED[calls]
    model = Script(*responses())
    assert run(base, model).model_dump(mode='json') == ARTICLE
    assert model.stages == stages and len(stages) == calls
    assert model.requests[0] is base  # the same request as standalone E2-v3


@pytest.mark.parametrize('responses,stages,error', [
    ([topic_rejected()], [INITIAL], UnsupportedTopic),
    ([topic_rejected(REJECTIONS[1])], [INITIAL], UnsupportedTopic),
    ([ModelResult('refused')], [INITIAL], InvalidModelOutput),
    ([ModelResult('incomplete')], [INITIAL], InvalidModelOutput),
    ([ModelUnavailable('x')], [INITIAL], ModelUnavailable),
    ([ModelTimeout('x')], [INITIAL], ModelTimeout),
    ([candidate(), complete(rejected_audit())], [INITIAL, VERIFY], UnsupportedTopic),
    ([candidate(), complete('{')], [INITIAL, VERIFY], InvalidModelOutput),
    ([candidate(), complete(audit(units=audit()['units'][1:]))], [INITIAL, VERIFY], InvalidModelOutput),
    ([candidate(), ModelResult('refused')], [INITIAL, VERIFY], InvalidModelOutput),
    ([candidate(), ModelResult('incomplete')], [INITIAL, VERIFY], InvalidModelOutput),
    ([candidate(), ModelUnavailable('x')], [INITIAL, VERIFY], ModelUnavailable),
    ([candidate(), ModelTimeout('x')], [INITIAL, VERIFY], ModelTimeout),
    ([short(), topic_rejected()], [INITIAL, REPAIR], UnsupportedTopic),
    ([short(), short()], [INITIAL, REPAIR], InvalidModelOutput),
    ([short(), candidate(body=[])], [INITIAL, REPAIR], InvalidModelOutput),
    ([short(), ModelUnavailable('x')], [INITIAL, REPAIR], ModelUnavailable),
    ([short(), candidate(), negative()], [INITIAL, REPAIR, VERIFY], InvalidModelOutput),
    ([short(), candidate(), complete(rejected_audit())], [INITIAL, REPAIR, VERIFY], UnsupportedTopic),
    ([candidate(), negative(), topic_rejected()], [INITIAL, VERIFY, REPAIR], UnsupportedTopic),
    ([candidate(), negative(), short()], [INITIAL, VERIFY, REPAIR], InvalidModelOutput),
    ([candidate(), negative(), candidate(), negative()], [INITIAL, VERIFY, REPAIR, VERIFY], InvalidModelOutput),
    ([candidate(), negative(), candidate(), complete('{')], [INITIAL, VERIFY, REPAIR, VERIFY], InvalidModelOutput),
    ([candidate(), negative(), candidate(), ModelTimeout('x')], [INITIAL, VERIFY, REPAIR, VERIFY], ModelTimeout)])
def test_failure_paths_stop_without_extra_calls(base, responses, stages, error):
    model = Script(*responses)
    with pytest.raises(error):
        run(base, model)
    assert model.stages == stages and model.responses == []


def test_repair_input_holds_no_model_text(base):
    marked = {**ARTICLE, 'headline': f'Explore {MARKER} planning'}
    spans = build_spans(Article.model_validate(marked))
    report = audit()
    report['units'][0] = {'id': 0, 'kind': 'content', 'proposals': [], 'facts': [
        {'claim': MARKER, 'excerpt': spans[0].text, 'status': 'unsupported', 'evidence': []}]}
    model = Script(candidate(headline=marked['headline']), complete(report), candidate(), complete(audit()))
    run(base, model)
    assert json.loads(model.requests[2].data) == {
        **json.loads(base.data), 'feedback': {'issues': ['non_supported_fact']}}
    assert MARKER in model.requests[1].data
    assert MARKER not in json.dumps(response_parameters(model.requests[2])) and MARKER not in model.requests[3].data


def test_structural_repair_input(base):
    model = Script(short(headline=MARKER), candidate(), complete(audit()))
    run(base, model)
    data = json.loads(model.requests[1].data)
    assert data.pop('feedback') == {'issues': ['body_total_word_count'], 'counts': {
        'headline': 1, 'lead': len(ARTICLE['lead'].split()), 'body_total': 9,
        'call_to_action': len(ARTICLE['call_to_action'].split()), 'paragraph_count': 3}}
    assert data == json.loads(base.data) and MARKER not in model.requests[1].data


def test_second_audit_uses_the_new_article(base):
    replacement = {**ARTICLE, 'headline': 'Discuss inventory planning together'}
    report = audit()
    report['units'][0]['proposals'][0]['excerpt'] = replacement['headline']
    model = Script(candidate(), negative(), candidate(headline=replacement['headline']), complete(report))
    assert run(base, model).headline == replacement['headline']
    assert json.loads(model.requests[3].data)['candidate']['spans'][0]['text'] == replacement['headline']


@pytest.mark.parametrize('policy', ['e2-v1', 'e2-v2', REPAIR, VERIFY])
def test_parent_policy_is_fixed(base, policy):
    with pytest.raises(ValueError, match='E2-v3 parent'):
        run(ModelRequest(base.data, policy), Script())


# Time and size limits

def test_per_call_and_overall_budgets(base):
    model = Script(candidate(), negative(), candidate(), complete(audit()), seconds=24.5)
    run(base, model)
    assert model.timeouts == [25, 25, 25, 25]
    model = Script(candidate(), negative(), candidate(), complete(audit()), seconds=10)
    run(base, model, deadline=45)
    assert model.timeouts == [25, 25, 25, 15]


@pytest.mark.parametrize('late_call', [0, 1, 2, 3])
def test_late_response_is_never_used(base, late_call):
    seconds = [1, 1, 1, 1]
    seconds[late_call] = 25
    model = Script(candidate(), negative(), candidate(), complete(audit()), seconds=seconds)
    with pytest.raises(ModelTimeout):
        run(base, model)
    assert len(model.requests) == late_call + 1


@pytest.mark.parametrize('deadline,calls', [(0, 0), (10, 1), (20, 2), (30, 3), (40, 4)])
def test_overall_deadline(base, deadline, calls):
    model = Script(candidate(), negative(), candidate(), complete(audit()), seconds=10)
    with pytest.raises(ModelTimeout):
        run(base, model, deadline=deadline)
    assert len(model.requests) == calls


def test_overall_cap_applies_even_with_a_later_deadline(base):
    model = Script(candidate(), seconds=0)
    ticks = iter([0, 0, 0, 120])  # start, call start, call end, after local checks
    with pytest.raises(ModelTimeout):
        run_e3_v2(base, model, 10_000, monotonic=lambda: next(ticks))
    assert model.stages == [INITIAL]


def test_deadline_rechecked_after_the_final_audit(base):
    model = Script(candidate(), complete(audit()))
    ticks = iter([0, 0, 0, 0, 0, 0, 120])  # the last value is read after the audit passed
    with pytest.raises(ModelTimeout):
        run_e3_v2(base, model, 120, monotonic=lambda: next(ticks))
    assert model.responses == []


def wire_size(request):
    return len(json.dumps(response_parameters(request), separators=(',', ':'))) + 2048


def test_input_limit_checked_for_every_stage():
    empty = request_for()
    # Each stage adds input, so evidence that fits one stage may not fit the next.
    room = 32_000 - wire_size(empty)
    fits = request_for(sender=SENDER_TEXT + 'x' * room)
    assert wire_size(fits) == 32_000
    with pytest.raises(ModelInputLimit):
        request_for(sender=SENDER_TEXT + 'x' * (room + 1))
    for first, unsent in ((candidate(), VERIFY), (short(), REPAIR)):
        model = Script(first)
        with pytest.raises(ModelInputLimit):
            run(fits, model)
        assert model.stages == [INITIAL], unsent


def test_oversized_candidate_is_not_repaired(base):
    model = Script(complete(' ' * (MAX_OUTPUT_BYTES + 1)))
    with pytest.raises(InvalidModelOutput):
        run(base, model)
    assert model.stages == [INITIAL]


# Known limits of the local checks. These reports are dishonest, yet accepted:
# only human review can find the defects.

def test_residual_false_nonclaim_is_not_detected(base):
    assert check(base, changed(0, kind='nonclaim', proposals=[])) == []


def test_residual_irrelevant_but_long_quote_is_not_detected(base):
    report = audit()
    report['units'][1]['facts'][0]['evidence'] = [ref('receiver', 'Fictional company: Harborline Distribution.')]
    assert check(base, report) == []


def test_residual_omitted_claim_inside_a_covered_span_is_not_detected(base):
    """The verifier reports the service but not the invented guarantee beside it."""
    text = 'Northfield provides planning and guarantees double profits'
    spans = build_spans(with_headline(text))
    report = changed(0, facts=[fact('Northfield provides planning', 'sender')], proposals=[])
    assert check_audit(complete(report), base, spans) == []


def test_residual_unreported_premise_in_proposal_is_not_detected(base):
    text = 'Given your existing partnership, explore a pilot'
    spans = build_spans(with_headline(text))
    assert check_audit(complete(changed(0, proposals=[proposal(text)])), base, spans) == []

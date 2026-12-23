"""The final POC configuration (E2-v5-Sol) over its complete local path, offline.

Multipart upload -> isolated PDF parser -> temporary SQLite -> E2V5SolService -> E2V5SolAdapter
-> installed OpenAI SDK -> httpx.MockTransport. The serialized provider body is compared with the
fingerprint approved in plan 89c6f51a... for case S01 (same fictional fixtures, same topic).

The governance gate itself (no external client while external processing is disabled) is
tested unchanged in tests/unit/test_e2_v5_sol.py. To exercise the wiring behind that gate,
these tests mark the adapter as an offline test double (app_mode=test); nothing here can reach
a network: the SDK has a mock transport, an invalid base URL and a dummy key.
"""
import hashlib
import json
from pathlib import Path

import httpx
import openai
import pytest
from fastapi.testclient import TestClient

from app.adapters.sqlite_store import SQLiteContextStore
from app.e2_v5_sol import policy
from app.e2_v5_sol.service import E2V5SolAdapter, E2V5SolSettings, create_e2_v5_sol_app
from app.synthetic_demo import ARTICLE, ScriptedDemoModel

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / 'tests' / 'fixtures' / 'synthetic'
TOPIC = 'Inventory planning'
# From the approved E2-v5-Sol plan (private preflight handover, 2026-12-18).
APPROVED_S01_REQUEST_SHA256 = '1bdc417e8d6c73c1bccb87963d1e0ac805eb217aac45effb3cdd6e55e4a93458'
APPROVED_STATIC_REQUEST_SHA256 = 'c763bf015b82e5126063f24832663298b6c73e15a36be19554dd64001b765c5a'
APPROVED_PROMPT_SHA256 = '8c7c2743966e306a1f5c956bebece28bee44169020e3e748db7a3fddc96878d1'


def canonical_sha256(value) -> str:
    """The fingerprint the evaluation runners record: sorted-key ASCII JSON."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True).encode()).hexdigest()


def envelope(article=ARTICLE, status='article', reason=None):
    return json.dumps({'status': status, 'article': article if status == 'article' else None, 'reason_code': reason})


class Provider:
    """Mock Responses API endpoint; records every HTTP request the SDK sends."""

    def __init__(self, text=None, *, http_status=200, model='gpt-6.2-sol', status='completed'):
        self.text, self.http_status, self.model, self.status = text or envelope(), http_status, model, status
        self.requests = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.http_status != 200:
            return httpx.Response(self.http_status, json={'error': {'message': 'mock failure'}})
        return httpx.Response(200, json={
            'id': 'resp_mock', 'object': 'response', 'created_at': 0, 'status': self.status, 'model': self.model,
            'service_tier': 'default', 'parallel_tool_calls': False, 'tool_choice': 'none', 'tools': [],
            'usage': {'input_tokens': 1045, 'output_tokens': 391, 'total_tokens': 1436,
                      'input_tokens_details': {'cached_tokens': 0}, 'output_tokens_details': {'reasoning_tokens': 0}},
            'output': [{'type': 'message', 'id': 'm', 'role': 'assistant', 'status': 'completed',
                        'content': [{'type': 'output_text', 'text': self.text, 'annotations': []}]}]})

    @property
    def bodies(self):
        return [json.loads(request.content) for request in self.requests]


@pytest.fixture
def offline_adapter(monkeypatch):
    # Test double only: lets create_app accept the real adapter in app_mode=test.
    monkeypatch.setattr(E2V5SolAdapter, 'requires_external_processing', False)


def run_case(tmp_path, provider, topic=TOPIC, *, articles=1):
    with httpx.Client(transport=httpx.MockTransport(provider), trust_env=False) as http:
        sdk = openai.OpenAI(api_key='offline-test-key', base_url='https://offline.invalid/v1', http_client=http)
        app = create_e2_v5_sol_app(settings=E2V5SolSettings(app_mode='test', app_scope='poc-test'),
                                   store=SQLiteContextStore(tmp_path / 'contexts.sqlite3'),
                                   model=E2V5SolAdapter(sdk))
        with TestClient(app, base_url='http://127.0.0.1') as client:
            files = {role: (f'{role}.pdf', (FIXTURES / f'{role}.pdf').read_bytes(), 'application/pdf')
                     for role in ('sender', 'receiver')}
            created = client.post('/contexts', files=files)
            assert created.status_code == 201
            context_id = created.json()['context_id']
            return context_id, [client.post('/articles', json={'context_id': context_id, 'prompt': topic})
                                for _ in range(articles)]


def test_final_configuration_constants():
    assert (policy.POLICY, policy.MODEL, policy.OVERRIDES, policy.CALL_SECONDS) == (
        'e2-v5-sol', 'gpt-6.2-sol', {'model': 'gpt-6.2-sol', 'reasoning': {'effort': 'low'},
                                     'service_tier': 'default'}, 25.0)
    assert hashlib.sha256(policy.INSTRUCTIONS_V5.encode()).hexdigest() == APPROVED_PROMPT_SHA256
    from app.model import ModelRequest
    assert canonical_sha256(policy.wire_parameters(ModelRequest('{}', policy.POLICY))) == \
        APPROVED_STATIC_REQUEST_SHA256


def test_full_path_sends_the_approved_request_once(tmp_path, offline_adapter):
    provider = Provider()
    _, (response,) = run_case(tmp_path, provider)
    assert response.status_code == 200 and response.json() == ARTICLE
    assert response.headers['X-Artifact-Mode'] == 'experimental'
    assert len(provider.requests) == 1
    sent = provider.requests[0]
    assert (sent.method, sent.url.path) == ('POST', '/v1/responses')
    assert sent.headers['x-stainless-retry-count'] == '0'
    body = provider.bodies[0]
    assert canonical_sha256(body) == APPROVED_S01_REQUEST_SHA256
    assert (body['model'], body['reasoning'], body['service_tier'], body['store'], body['tools'],
            body['tool_choice'], body['truncation'], body['max_output_tokens']) == (
        'gpt-6.2-sol', {'effort': 'low'}, 'default', False, [], 'none', 'disabled', 2000)
    evidence = json.loads(body['input'])
    assert json.dumps(evidence).count('"role"') >= 2  # role-separated sender and receiver evidence
    assert 'previous_response_id' not in body and 'stream' not in body


def test_context_is_reused_with_one_call_per_article(tmp_path, offline_adapter):
    provider = Provider()
    _, responses = run_case(tmp_path, provider, articles=2)
    assert [r.status_code for r in responses] == [200, 200]
    assert len(provider.requests) == 2 and provider.bodies[0] == provider.bodies[1]


@pytest.mark.parametrize('provider,status,code', [
    (Provider(http_status=500), 503, 'MODEL_UNAVAILABLE'),
    (Provider(http_status=429), 503, 'MODEL_UNAVAILABLE'),
    (Provider(http_status=408), 503, 'MODEL_UNAVAILABLE'),
    (Provider(model='gpt-5.4-mini-2026-03-17'), 502, 'INVALID_MODEL_OUTPUT'),
    (Provider(model='gpt-6.1-terra'), 502, 'INVALID_MODEL_OUTPUT'),
    (Provider(status='incomplete'), 502, 'INVALID_MODEL_OUTPUT'),
    (Provider('not json'), 502, 'INVALID_MODEL_OUTPUT'),
    (Provider(envelope({**ARTICLE, 'lead': 'Too short.'})), 502, 'INVALID_MODEL_OUTPUT'),
    (Provider(envelope(status='unsupported_topic', reason='essential_premise_unsupported')), 422,
     'UNSUPPORTED_TOPIC'),
])
def test_failures_map_to_safe_errors_after_exactly_one_request(tmp_path, offline_adapter, provider, status, code):
    _, (response,) = run_case(tmp_path, provider)
    assert response.status_code == status
    assert set(response.json()) == {'error'} and response.json()['error']['code'] == code
    assert 'mock failure' not in response.text and ARTICLE['lead'] not in response.text
    assert len(provider.requests) == 1  # no SDK retry, no repair, no fallback


def test_sdk_timeout_maps_to_504_without_retry(tmp_path, offline_adapter):
    provider = Provider()

    def timeout(request):
        provider.requests.append(request)
        raise httpx.ReadTimeout('mock timeout', request=request)
    _, (response,) = run_case(tmp_path, timeout)
    assert response.status_code == 504 and response.json()['error']['code'] == 'UPSTREAM_TIMEOUT'
    assert len(provider.requests) == 1


def test_disabled_processing_is_a_controlled_503_without_provider_call(tmp_path):
    """Normal startup without an authorized client: contexts work, articles fail closed."""
    app = create_e2_v5_sol_app(settings=E2V5SolSettings(app_mode='test', app_scope='poc-test'),
                               store=SQLiteContextStore(tmp_path / 'contexts.sqlite3'))
    with TestClient(app, base_url='http://127.0.0.1') as client:
        files = {role: (f'{role}.pdf', (FIXTURES / f'{role}.pdf').read_bytes(), 'application/pdf')
                 for role in ('sender', 'receiver')}
        context_id = client.post('/contexts', files=files).json()['context_id']
        response = client.post('/articles', json={'context_id': context_id, 'prompt': TOPIC})
    assert response.status_code == 503 and response.json()['error']['code'] == 'MODEL_UNAVAILABLE'


def test_real_adapter_is_refused_while_external_processing_is_disabled():
    with pytest.raises(ValueError, match='not authorized'):
        create_e2_v5_sol_app(settings=E2V5SolSettings(app_mode='test'), model=E2V5SolAdapter(object()))


def test_synthetic_text_cannot_carry_the_experimental_label():
    with pytest.raises(ValueError, match='labelled synthetic'):
        create_e2_v5_sol_app(settings=E2V5SolSettings(app_mode='test'), model=ScriptedDemoModel())


def test_container_default_entry_point_is_the_final_configuration():
    dockerfile = (ROOT / 'Dockerfile').read_text(encoding='utf-8')
    api = dockerfile.split('FROM base AS api', 1)[1].split('FROM base AS ui', 1)[0]
    assert 'EXTERNAL_PROCESSING_ALLOWED=false' in api
    command = next(line for line in api.splitlines() if line.startswith('CMD'))
    assert 'GENERATION_POLICY=e2-v5-sol exec' in command and 'app.e2_v5_sol.service:create_e2_v5_sol_app' in command
    # The policy is scoped to the default command, so the compose synthetic command is unaffected.
    assert not any(line.startswith('ENV') and 'GENERATION_POLICY' in line for line in api.splitlines())

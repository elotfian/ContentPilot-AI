"""Installed OpenAI SDK over an httpx mock transport: no network, dummy key only.

HTTP tests inject the adapter through a plain test double, so the application's
external-processing gate is neither changed nor exercised here.
"""
import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient

import openai

from app.adapters.openai_responses import OpenAIResponsesAdapter
from app.config import Settings
from app.domain import Context, Page, SourceDocument
from app.main import create_app
from app.model import (MODEL_ID, InvalidModelOutput, ModelRequest, ModelTimeout,
                       ModelUnavailable, response_parameters)
from app.synthetic_demo import RECEIVER_TEXT, SENDER_TEXT, TOPIC

MARKER = 'private-upstream-marker'
JSON_TYPE = 'application/json'
REQUEST = ModelRequest('{}', 'e2-v2')
RECORDED = json.loads((Path(__file__).resolve().parents[1] / 'fixtures' / 'synthetic'
                       / 'recorded_candidates.json').read_text(encoding='utf-8'))
# These raised JSONDecodeError, UnicodeDecodeError or RecursionError before the adapter corrections.
UNDECODABLE = [
    pytest.param(b'{"id": "' + MARKER.encode(), id='truncated'),
    pytest.param(b'', id='empty'),
    pytest.param(b'<html>' + MARKER.encode() + b'</html>', id='html-labelled-json'),
    pytest.param(b'{"id": "' + MARKER.encode() + b'\xff"}', id='invalid-utf8'),
    pytest.param(b'[' * 200_000, id='extreme-nesting'),
]


@pytest.fixture
def provider():
    """Build real SDK adapters around a scripted transport and record requests."""
    clients, requests = [], []

    def build(handler):
        def respond(request):
            assert request.url.host == 'offline.invalid'
            requests.append(request)
            return handler(request)
        http = httpx.Client(transport=httpx.MockTransport(respond), trust_env=False)
        clients.append(http)
        # SDK retries are enabled here; the adapter itself must disable them.
        return OpenAIResponsesAdapter(openai.OpenAI(
            api_key='offline-test-key', base_url='https://offline.invalid/v1',
            http_client=http, max_retries=2))

    build.requests = requests
    yield build
    for client in clients:
        client.close()


def raw(content, content_type=JSON_TYPE, status=200):
    return lambda request: httpx.Response(status, content=content, headers={'content-type': content_type})


def completed(envelope):
    return raw(json.dumps({
        'id': 'resp_mock', 'object': 'response', 'created_at': 0, 'status': 'completed',
        'model': MODEL_ID, 'error': None, 'incomplete_details': None, 'instructions': None,
        'metadata': {}, 'parallel_tool_calls': False, 'temperature': 1, 'top_p': 1,
        'tool_choice': 'none', 'tools': [],
        'output': [{'type': 'message', 'id': 'msg_mock', 'role': 'assistant', 'status': 'completed',
                    'content': [{'type': 'output_text', 'text': json.dumps(envelope), 'annotations': []}]}],
        'usage': {'input_tokens': 5, 'input_tokens_details': {'cached_tokens': 0}, 'output_tokens': 3,
                  'output_tokens_details': {'reasoning_tokens': 0}, 'total_tokens': 8},
    }).encode())


@pytest.mark.parametrize('content', UNDECODABLE)
def test_undecodable_body_is_invalid_output(provider, content):
    with pytest.raises(InvalidModelOutput) as caught:
        provider(raw(content)).generate(REQUEST, 3)
    assert MARKER not in str(caught.value)
    assert len(provider.requests) == 1


@pytest.mark.parametrize('content,content_type', [
    (b'<html></html>', 'text/html'), (b'null', JSON_TYPE), (b'[]', JSON_TYPE),
    (b'{}', JSON_TYPE), (json.dumps({'status': 'completed', 'model': MODEL_ID}).encode(), JSON_TYPE),
])
def test_wrong_response_shape_is_invalid_output(provider, content, content_type):
    with pytest.raises(InvalidModelOutput):
        provider(raw(content, content_type)).generate(REQUEST, 3)


@pytest.mark.parametrize('status', [401, 429, 500])
def test_http_errors_stay_unavailable(provider, status):
    # The error body is malformed too: the status must still decide the category.
    with pytest.raises(ModelUnavailable):
        provider(raw(b'{bad', status=status)).generate(REQUEST, 3)
    assert len(provider.requests) == 1


@pytest.mark.parametrize('failure,expected', [
    (httpx.ReadTimeout, ModelTimeout), (httpx.ConnectError, ModelUnavailable)])
def test_transport_errors_unchanged(provider, failure, expected):
    def fail(request):
        raise failure('offline', request=request)
    with pytest.raises(expected):
        provider(fail).generate(REQUEST, 3)
    assert len(provider.requests) == 1


def test_unrelated_errors_are_not_reclassified(provider):
    with pytest.raises(ValueError, match='Unknown model policy'):
        provider(raw(b'{}')).generate(ModelRequest('{}', 'unknown-policy'), 3)
    assert provider.requests == []

    class BrokenClient:
        def with_options(self, **kwargs):
            raise ValueError('configuration failure')
    with pytest.raises(ValueError, match='configuration failure'):
        OpenAIResponsesAdapter(BrokenClient()).generate(REQUEST, 3)


class MemoryStore:
    def __init__(self):
        now = datetime.now(timezone.utc)
        self.context = Context(
            uuid4(), 'test', SourceDocument('sender', (Page(1, SENDER_TEXT),), 'a' * 64, 'synthetic'),
            SourceDocument('receiver', (Page(1, RECEIVER_TEXT),), 'b' * 64, 'synthetic'),
            now, now + timedelta(hours=1))

    def purge_expired(self, now):
        return 0

    def get_active(self, context_id, scope_id, now):
        return self.context if context_id == self.context.id else None


class OfflineModel:
    """Delegates to the real adapter, whose transport is always mocked here."""
    def __init__(self, adapter):
        self.adapter = adapter

    def generate(self, request, timeout_s):
        return self.adapter.generate(request, timeout_s)


def post_article(adapter):
    store = MemoryStore()
    app = create_app(Settings(app_mode='test', app_scope='test'), store=store, model=OfflineModel(adapter))
    with TestClient(app, base_url='http://127.0.0.1') as client:
        return client.post('/articles', json={'context_id': str(store.context.id), 'prompt': TOPIC})


def check_invalid_output(response):
    assert response.status_code == 502, response.text
    error = response.json()['error']
    assert set(error) == {'code', 'message', 'request_id'}
    assert error['code'] == 'INVALID_MODEL_OUTPUT'
    assert error['request_id'] == response.headers['X-Request-ID']
    assert 'X-Artifact-Mode' not in response.headers


@pytest.mark.parametrize('content', UNDECODABLE)
def test_undecodable_body_is_http_502(provider, caplog, content):
    caplog.set_level(logging.INFO)
    response = post_article(provider(raw(content)))
    check_invalid_output(response)
    assert len(provider.requests) == 1
    for text in (response.text, caplog.text):
        assert MARKER not in text and 'offline-test-key' not in text


@pytest.mark.parametrize('name', ['short_body', 'four_paragraphs'])
def test_completed_response_rejected_locally(provider, caplog, name):
    caplog.set_level(logging.INFO, logger='app.generation')
    response = post_article(provider(completed(RECORDED[name])))
    check_invalid_output(response)
    assert 'model_attempt status=complete' in caplog.text  # the provider did finish
    assert len(provider.requests) == 1


def test_completed_valid_response_accepted(provider):
    response = post_article(provider(completed(RECORDED['structurally_valid'])))
    assert response.status_code == 200, response.text
    assert response.json() == RECORDED['structurally_valid']['article']
    sent = json.loads(provider.requests[0].content)
    assert sent == response_parameters(ModelRequest(sent['input']))

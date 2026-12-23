"""E2-v4-Sol-V requests and workflow: generate once, check, verify once, accept or reject.

The two calls are written out one after the other. There is no loop, so a third call,
a retry, a repair or a fallback to another model cannot happen.
"""
import json
import time
from typing import Callable

from app.article import Article
from app.e3_v2 import Span, build_spans
from app.generation import decode_envelope
from app.model import (E2_V4_POLICY_VERSION, FRAME_RESERVE, MAX_INPUT_TOKENS, InvalidModelOutput, ModelClient,
                       ModelInputLimit, ModelRequest, ModelResult, ModelTimeout, response_parameters)
from app.sol_v.audit import REPORT_SCHEMA, VERIFY_INSTRUCTIONS, check_report

POLICY = 'e2-v4-sol-v'
GENERATOR_MODEL = 'gpt-6.2-sol'
VERIFIER_MODELS = {'sol': 'gpt-6.2-sol', 'terra': 'gpt-6.1-terra'}
VERIFY_POLICIES = {name: f'sol-v-verify-v1-{name}' for name in VERIFIER_MODELS}
STAGE_MODELS = {E2_V4_POLICY_VERSION: GENERATOR_MODEL,
                **{VERIFY_POLICIES[name]: model for name, model in VERIFIER_MODELS.items()}}
CALL_SECONDS = 25.0
MAX_CALLS = 2
OVERALL_SECONDS = CALL_SECONDS * MAX_CALLS


def wire_parameters(request: ModelRequest) -> dict:
    """Complete provider parameters of one stage. The generation request is the approved E2-v4-Sol request."""
    if request.policy_version not in STAGE_MODELS:
        raise ValueError('Unknown Sol-V stage.')
    # Caps, storage, tools and truncation come from E2-v4 for both stages.
    params = response_parameters(ModelRequest(request.data, E2_V4_POLICY_VERSION))
    params.update(model=STAGE_MODELS[request.policy_version], reasoning={'effort': 'low'}, service_tier='default')
    if request.policy_version != E2_V4_POLICY_VERSION:
        params['instructions'] = VERIFY_INSTRUCTIONS
        # Fresh copy, so an adapter cannot change the shared schema.
        params['text']['format'].update(name='evidence_report_v1', schema=json.loads(json.dumps(REPORT_SCHEMA)))
    return params


def precheck_size(request: ModelRequest) -> int:
    """Conservative engineering bound (wire bytes plus reserve), not a tokenizer count."""
    return len(json.dumps(wire_parameters(request), ensure_ascii=True, separators=(',', ':'))) + FRAME_RESERVE


def verification_request(base: ModelRequest, spans: tuple[Span, ...], verifier: str) -> ModelRequest:
    """The complete original evidence plus the numbered article text."""
    if verifier not in VERIFY_POLICIES:
        raise ValueError('Unknown verifier.')
    data = {**json.loads(base.data), 'spans': [{'id': s.id, 'field': s.field, 'text': s.text} for s in spans]}
    return ModelRequest(json.dumps(data, ensure_ascii=False, separators=(',', ':')), VERIFY_POLICIES[verifier])


def run_sol_v(base: ModelRequest, model: ModelClient, deadline: float, *, verifier: str = 'sol',
              monotonic: Callable[[], float] = time.monotonic) -> Article:
    """Return the generated article unchanged, or raise. One or two model calls."""
    if base.policy_version != E2_V4_POLICY_VERSION or verifier not in VERIFY_POLICIES:
        raise ValueError('Sol-V needs an E2-v4 request and a known verifier.')
    deadline = min(deadline, monotonic() + OVERALL_SECONDS)

    def in_time() -> None:
        if monotonic() >= deadline:
            raise ModelTimeout('Sol-V deadline elapsed.')

    def call(request: ModelRequest) -> ModelResult:
        if precheck_size(request) > MAX_INPUT_TOKENS:
            raise ModelInputLimit('Conservative input budget exceeded.')
        in_time()
        started = monotonic()
        budget = min(CALL_SECONDS, deadline - started)
        if budget <= 0:
            raise ModelTimeout('Sol-V deadline elapsed.')
        result = model.generate(request, budget)
        if monotonic() - started >= budget:
            raise ModelTimeout('Sol-V response too late.')
        return result

    article = decode_envelope(call(base))  # raises on a rejected topic or any failed article check
    spans = build_spans(article)
    request = verification_request(base, spans, verifier)
    issues = check_report(call(request), request, spans)
    in_time()
    if issues:
        raise InvalidModelOutput('The verifier did not accept the article.')
    return article

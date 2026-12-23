"""Generation for the configured policy; no transport retries, tools or article persistence."""
import logging
import time
from datetime import datetime, timezone
from typing import Callable
from uuid import UUID
from app.article import Article, strict_json_loads
from app.model import (ModelClient, ModelResult, ModelUnavailable, ModelTimeout,
    InvalidModelOutput, UnsupportedTopic, ContextNotFound, MAX_OUTPUT_BYTES,
    REASONS, POLICY_VERSION, E2_V3_POLICY_VERSION, ModelRequest, build_request)
from app.e3_v2 import run_e3_v2
from app.ports import ContextStore

ATTEMPT_SECONDS=25.0
OVERALL_SECONDS=120.0
E3_V2_RUNNER='e3-v2'
# Total time per request: one call for E2, up to four calls for E3-v2.
POLICY_SECONDS={POLICY_VERSION:ATTEMPT_SECONDS,E2_V3_POLICY_VERSION:ATTEMPT_SECONDS,E3_V2_RUNNER:OVERALL_SECONDS}


def decode_envelope(result: ModelResult) -> Article:
    if not isinstance(result,ModelResult) or result.status != 'complete' or type(result.payload) is not str:
        raise InvalidModelOutput('Model did not complete successfully.')
    try:
        if len(result.payload.encode('utf-8'))>MAX_OUTPUT_BYTES:
            raise ValueError('Output too large.')
        envelope=strict_json_loads(result.payload)
        if type(envelope) is not dict or set(envelope)!={'status','article','reason_code'}:
            raise ValueError('Invalid envelope.')
        if envelope['status']=='unsupported_topic' and envelope['article'] is None and envelope['reason_code'] in REASONS:
            raise UnsupportedTopic('Topic rejected by baseline policy.')
        if envelope['status']!='article' or envelope['reason_code'] is not None or type(envelope['article']) is not dict:
            raise ValueError('Invalid discriminant.')
        return Article.model_validate(envelope['article'])
    except (ValueError,TypeError,RecursionError) as exc:
        raise InvalidModelOutput('Invalid structured result.') from exc


class MeteredModel:
    """Log safe facts about every attempt: fixed stage, status, token counts and time."""
    def __init__(self,model:ModelClient,monotonic:Callable[[],float]):
        self.model,self.monotonic=model,monotonic

    def generate(self,request:ModelRequest,timeout_s:float)->ModelResult:
        log=logging.getLogger(__name__).info
        start=self.monotonic()
        try:
            result=self.model.generate(request,timeout_s)
        except Exception as exc:
            log('model_attempt status=error stage=%s type=%s input_tokens=unknown output_tokens=unknown elapsed_ms=%d',
                request.policy_version,type(exc).__name__,int((self.monotonic()-start)*1000))
            raise
        valid=isinstance(result,ModelResult)
        usage=result.usage if valid else None
        log('model_attempt status=%s stage=%s input_tokens=%s output_tokens=%s elapsed_ms=%d',
            result.status if valid and result.status in ('complete','refused','incomplete') else 'invalid',
            request.policy_version,usage.input_tokens if usage else None,usage.output_tokens if usage else None,
            int((self.monotonic()-start)*1000))
        return result


class GenerationService:
    def __init__(self,store:ContextStore,model:ModelClient|None,scope_id:str,*,policy:str=POLICY_VERSION,clock:Callable[[],datetime]=lambda:datetime.now(timezone.utc),monotonic:Callable[[],float]=time.monotonic):
        # Chosen by application configuration, never by the HTTP request.
        if policy not in POLICY_SECONDS:raise ValueError('Unknown generation policy.')
        self.store,self.model,self.scope_id,self.policy=store,model,scope_id,policy
        self.clock,self.monotonic=clock,monotonic

    def generate(self,context_id:UUID,topic:str,deadline:float)->Article:
        def remaining():
            seconds=deadline-self.monotonic()
            if seconds<=0:raise ModelTimeout('Generation deadline elapsed.')
            return seconds
        remaining()
        context=self.store.get_active(context_id,self.scope_id,self.clock())
        if context is None:raise ContextNotFound('Context unavailable.')
        remaining()
        if self.model is None:raise ModelUnavailable('No authorized model configured.')
        model=MeteredModel(self.model,self.monotonic)
        if self.policy==E3_V2_RUNNER:
            request=build_request(context,topic,policy_version=E2_V3_POLICY_VERSION)
            article=run_e3_v2(request,model,deadline,monotonic=self.monotonic)
        else:
            request=build_request(context,topic,policy_version=self.policy)
            timeout=min(ATTEMPT_SECONDS,remaining())
            start=self.monotonic()
            result=model.generate(request,timeout)
            remaining()
            if self.monotonic()-start>=timeout:raise ModelTimeout('Attempt deadline elapsed.')
            article=decode_envelope(result)
        remaining()
        # Fail closed if context is deleted/expired or changed during inference.
        if self.store.get_active(context_id,self.scope_id,self.clock())!=context:
            raise ContextNotFound('Context unavailable.')
        remaining()
        return article

"""Wiring of E2-v4-Sol-V: settings, provider adapter, generation service and application factory."""
import logging
import os
import re
from contextlib import asynccontextmanager
from dataclasses import dataclass
from json import JSONDecodeError
from time import monotonic
from types import SimpleNamespace
from typing import Any, Literal

from fastapi import FastAPI

from app.adapters.openai_responses import decode_response
from app.article import Article
from app.article_api import GenerationRunner
from app.config import Settings
from app.generation import GenerationService, MeteredModel
from app.main import create_app
from app.model import (E2_V4_POLICY_VERSION, MODEL_ID, ContextNotFound, InvalidModelOutput, ModelClient, ModelRequest,
                       ModelResult, ModelTimeout, ModelUnavailable, Usage, build_request)
from app.sol_v.pipeline import OVERALL_SECONDS, run_sol_v, wire_parameters


class SolVSettings(Settings):
    """Selected with GENERATION_POLICY=e2-v4-sol-v, which every other factory refuses."""
    generation_policy: Literal['e2-v4-sol-v'] = 'e2-v4-sol-v'
    verifier: Literal['sol', 'terra'] = 'sol'

    @classmethod
    def from_env(cls) -> 'SolVSettings':
        return cls(**{**super().from_env().model_dump(), 'verifier': os.getenv('SOL_V_VERIFIER', 'sol')})


@dataclass(frozen=True)
class DetailedUsage(Usage):
    """Reasoning tokens are part of the output tokens; cached and written tokens are part of the input."""
    reasoning_tokens: int | None = None
    cached_tokens: int | None = None
    cache_write_tokens: int | None = None


class SolVAdapter:
    """One SDK call per generate(), without SDK retries. The application refuses it while external processing is off."""
    requires_external_processing = True

    def __init__(self, client: Any):
        self.client = client

    def generate(self, request: ModelRequest, timeout_s: float) -> ModelResult:
        import openai
        params, started = wire_parameters(request), monotonic()
        try:
            response = self.client.with_options(max_retries=0, timeout=timeout_s).responses.create(**params)
        except openai.APITimeoutError as exc:
            raise ModelTimeout('Provider timeout.') from exc
        except openai.APIError as exc:
            raise ModelUnavailable('Provider request failed.') from exc
        except (JSONDecodeError, UnicodeDecodeError, RecursionError) as exc:
            raise InvalidModelOutput('Undecodable provider response.') from exc
        try:
            returned = response.model
            # No dated snapshot is documented for these models; a dated form of the same name is accepted.
            if type(returned) is not str or not re.fullmatch(re.escape(params['model']) + r'(-\d{4}-\d{2}-\d{2})?',
                                                             returned):
                raise InvalidModelOutput('Unexpected model.')
            # decode_response only knows the pinned mini model; the real name was checked above.
            view = SimpleNamespace(model=MODEL_ID, usage=None, status=response.status, output=response.output)
            result = decode_response(view, int((monotonic() - started) * 1000))
            return ModelResult(result.status, result.payload, self._usage(response.usage), returned, result.elapsed_ms)
        except (AttributeError, TypeError, UnicodeError) as exc:
            raise InvalidModelOutput('Invalid provider response.') from exc

    @staticmethod
    def _usage(usage) -> DetailedUsage | None:
        if usage is None:
            return None
        inputs, outputs = (getattr(usage, f'{side}_tokens_details', None) for side in ('input', 'output'))
        return DetailedUsage(usage.input_tokens, usage.output_tokens, getattr(outputs, 'reasoning_tokens', None),
                             getattr(inputs, 'cached_tokens', None), getattr(inputs, 'cache_write_tokens', None))


class _UsageLog:
    """Adds the token details needed for pricing to the existing per-attempt log. Counts only."""
    def __init__(self, model: ModelClient):
        self.model = model

    def generate(self, request: ModelRequest, timeout_s: float) -> ModelResult:
        result = self.model.generate(request, timeout_s)
        if isinstance(result, ModelResult) and isinstance(result.usage, DetailedUsage):
            logging.getLogger(__name__).info(
                'model_usage stage=%s reasoning_tokens=%s cached_tokens=%s cache_write_tokens=%s',
                request.policy_version, result.usage.reasoning_tokens, result.usage.cached_tokens,
                result.usage.cache_write_tokens)
        return result


class SolVService(GenerationService):
    """The existing service with the Sol-V workflow in place of the configured policy."""
    def __init__(self, store, model, scope_id: str, *, verifier: str = 'sol', **clocks):
        super().__init__(store, model, scope_id, **clocks)
        self.verifier = verifier

    def generate(self, context_id, topic: str, deadline: float) -> Article:
        def active_context():
            if self.monotonic() >= deadline:
                raise ModelTimeout('Generation deadline elapsed.')
            found = self.store.get_active(context_id, self.scope_id, self.clock())
            if found is None:
                raise ContextNotFound('Context unavailable.')
            return found

        context = active_context()
        if self.model is None:
            raise ModelUnavailable('No authorized model configured.')
        article = run_sol_v(build_request(context, topic, policy_version=E2_V4_POLICY_VERSION),
                            MeteredModel(_UsageLog(self.model), self.monotonic), deadline,
                            verifier=self.verifier, monotonic=self.monotonic)
        # Fail closed if the context was deleted, expired or changed during inference.
        if active_context() != context:
            raise ContextNotFound('Context unavailable.')
        if self.monotonic() >= deadline:
            raise ModelTimeout('Generation deadline elapsed.')
        return article


def create_sol_v_app(client: Any = None, *, settings: SolVSettings | None = None, store=None, parser=None,
                     model: ModelClient | None = None) -> FastAPI:
    """The normal application with the Sol-V service. Never reads a key or creates a client.

    Without a client, POST /articles answers 503. create_app still refuses an external
    client while external processing is disabled, which is currently always.
    """
    settings = settings if settings is not None else SolVSettings.from_env()
    if client is not None and model is not None:
        raise ValueError('Give a client or a model, not both.')
    model = SolVAdapter(client) if client is not None else model
    # create_app does not know this policy. The e2-v3 setting only selects experimental mode and
    # its database; the service built for it is replaced below, before any request is served.
    shared = {name: getattr(settings, name) for name in Settings.model_fields if name != 'generation_policy'}
    application = create_app(Settings(**shared, generation_policy='e2-v3'), store=store, parser=parser, model=model)
    application.state.settings = settings
    startup = application.router.lifespan_context

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async with startup(app) as state:
            app.state.generation_runner = GenerationRunner(
                SolVService(app.state.store, model, settings.app_scope, verifier=settings.verifier),
                timeout_s=OVERALL_SECONDS)
            yield state

    application.router.lifespan_context = lifespan
    return application

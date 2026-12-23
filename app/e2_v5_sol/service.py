"""Wiring of E2-v5-Sol: settings, provider adapter, generation service and application factory."""
import re
from contextlib import asynccontextmanager
from json import JSONDecodeError
from time import monotonic
from types import SimpleNamespace
from typing import Any, Literal

from fastapi import FastAPI

from app.adapters.openai_responses import decode_response
from app.article import Article
from app.article_api import GenerationRunner
from app.config import Settings
from app.e2_v5_sol.policy import CALL_SECONDS, build_v5_request, wire_parameters
from app.generation import GenerationService, MeteredModel, decode_envelope
from app.main import create_app
from app.model import (MODEL_ID, ContextNotFound, InvalidModelOutput, ModelClient, ModelRequest, ModelResult,
                       ModelTimeout, ModelUnavailable)
from app.sol_v.service import DetailedUsage, SolVAdapter, _UsageLog


class E2V5SolSettings(Settings):
    """Selected with GENERATION_POLICY=e2-v5-sol, which every other factory refuses."""
    generation_policy: Literal['e2-v5-sol'] = 'e2-v5-sol'


class E2V5SolAdapter:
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
            # No dated snapshot is documented; a dated form of the same name is accepted.
            if type(returned) is not str or not re.fullmatch(re.escape(params['model']) + r'(-\d{4}-\d{2}-\d{2})?',
                                                             returned):
                raise InvalidModelOutput('Unexpected model.')
            # decode_response only knows the pinned mini model; the real name was checked above.
            view = SimpleNamespace(model=MODEL_ID, usage=None, status=response.status, output=response.output)
            result = decode_response(view, int((monotonic() - started) * 1000))
            usage: DetailedUsage | None = SolVAdapter._usage(response.usage)
            return ModelResult(result.status, result.payload, usage, returned, result.elapsed_ms)
        except (AttributeError, TypeError, UnicodeError) as exc:
            raise InvalidModelOutput('Invalid provider response.') from exc


class E2V5SolService(GenerationService):
    """The existing service with exactly one E2-v5-Sol call in place of the configured policy."""

    def generate(self, context_id, topic: str, deadline: float) -> Article:
        def remaining() -> float:
            seconds = deadline - self.monotonic()
            if seconds <= 0:
                raise ModelTimeout('Generation deadline elapsed.')
            return seconds

        remaining()
        context = self.store.get_active(context_id, self.scope_id, self.clock())
        if context is None:
            raise ContextNotFound('Context unavailable.')
        remaining()
        if self.model is None:
            raise ModelUnavailable('No authorized model configured.')
        request = build_v5_request(context, topic)
        timeout = min(CALL_SECONDS, remaining())
        start = self.monotonic()
        result = MeteredModel(_UsageLog(self.model), self.monotonic).generate(request, timeout)
        remaining()
        if self.monotonic() - start >= timeout:
            raise ModelTimeout('Attempt deadline elapsed.')
        article = decode_envelope(result)  # raises on a rejected topic or any failed article check
        # Fail closed if the context was deleted, expired or changed during inference.
        if self.store.get_active(context_id, self.scope_id, self.clock()) != context:
            raise ContextNotFound('Context unavailable.')
        remaining()
        return article


def create_e2_v5_sol_app(client: Any = None, *, settings: E2V5SolSettings | None = None, store=None, parser=None,
                         model: ModelClient | None = None) -> FastAPI:
    """The normal application with the E2-v5-Sol service. Never reads a key or creates a client.

    Without a client, POST /articles answers 503. create_app still refuses an external
    client while external processing is disabled, which is currently always.
    """
    settings = settings if settings is not None else E2V5SolSettings.from_env()
    if client is not None and model is not None:
        raise ValueError('Give a client or a model, not both.')
    model = E2V5SolAdapter(client) if client is not None else model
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
                E2V5SolService(app.state.store, model, settings.app_scope), timeout_s=CALL_SECONDS)
            yield state

    application.router.lifespan_context = lifespan
    return application

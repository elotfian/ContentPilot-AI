"""FastAPI composition root: dependencies are wired here, not in the service."""
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from uuid import UUID

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, ConfigDict
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException
from anyio import CancelScope

from app.adapters.isolated_pdf import IsolatedPdfParser
from app.adapters.sqlite_store import SQLiteContextStore
from app.config import Settings
from app.http_policy import ApiError, RequestPolicy, error_response
from app.ingestion import ContextService
from app.ports import ContextStore, PdfParser
from app.uploads import process_upload
from app.model import ModelClient
from app.generation import POLICY_SECONDS, GenerationService
from app.article_api import GenerationRunner, article_openapi, generate_article


class ContextCreated(BaseModel):
    model_config = ConfigDict(extra="forbid")
    context_id: UUID


def create_app(settings: Settings | None = None, *,
               store: ContextStore | None = None,
               parser: PdfParser | None = None,
               model: ModelClient | None = None) -> FastAPI:
    settings = settings if settings is not None else Settings.from_env()

    if model is not None:
        experimental = settings.artifact_mode == "experimental"
        if getattr(model, "requires_external_processing", False):
            if not (settings.external_processing_allowed and experimental):
                raise ValueError("External model processing is not authorized.")
        elif settings.app_mode != "test":
            raise ValueError("Offline model injection requires test mode.")
        if experimental and getattr(model, "synthetic_only", False):
            raise ValueError("Scripted demonstration text must be labelled synthetic.")

    @asynccontextmanager
    async def lifespan(application):
        active_store = store if store is not None else SQLiteContextStore(settings.sqlite_path)
        active_parser = parser if parser is not None else IsolatedPdfParser()
        # Fail startup if storage is unavailable; don't start a broken API.
        await run_in_threadpool(active_store.purge_expired, datetime.now(timezone.utc))
        application.state.store = active_store
        application.state.context_service = ContextService(
            active_parser, active_store, scope_id=settings.app_scope,
            ttl_seconds=settings.context_ttl_seconds,
        )
        application.state.generation_runner = GenerationRunner(
            GenerationService(active_store, model, settings.app_scope, policy=settings.generation_policy),
            timeout_s=POLICY_SECONDS[settings.generation_policy],
        )
        yield

    application = FastAPI(title="Marketing AI API", version="0.1.0", lifespan=lifespan)
    application.state.settings = settings
    application.add_middleware(RequestPolicy)

    @application.exception_handler(ApiError)
    async def api_error(request: Request, exc: ApiError):
        return error_response(exc.code, request.state.request_id)

    @application.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        return error_response("INVALID_REQUEST", request.state.request_id)

    @application.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        code = {404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED", 400: "REQUEST_REJECTED", 413: "LIMIT_EXCEEDED", 415: "UNSUPPORTED_MEDIA_TYPE", 422: "INVALID_REQUEST"}.get(exc.status_code, "INTERNAL_ERROR")
        headers = {k: v for k, v in (exc.headers or {}).items() if k.lower() == "allow"}
        return error_response(code, request.state.request_id, headers)

    @application.post("/contexts", status_code=201, response_model=ContextCreated,
                      openapi_extra={"requestBody": {"required": True, "content": {"multipart/form-data": {"schema": {"type": "object", "required": ["sender", "receiver"], "additionalProperties": False, "properties": {role: {"type": "string", "format": "binary"} for role in ("sender", "receiver")}}}}}})
    async def create_context(request: Request):
        body = await request.body()  # already bounded by RequestPolicy
        # AnyIO's default worker wait plus a shield keeps the ingestion slot
        # occupied through extraction/storage for normal ASGI cancellation.
        with CancelScope(shield=True):
            context_id = await run_in_threadpool(
                process_upload, request.state.ingestion_worker_slot,
                request.app.state.context_service,
                request.headers["content-type"], body,
            )
        return ContextCreated(context_id=context_id)

    application.add_api_route("/articles", generate_article, methods=["POST"],
                              openapi_extra=article_openapi(settings.artifact_mode))

    return application

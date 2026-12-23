"""HTTP request validation and bounded generation worker lifecycle."""
import asyncio
import time
import unicodedata
from threading import Lock
from uuid import UUID
from fastapi import Request
from starlette.responses import JSONResponse
from app.article import strict_json_loads
from app.domain import StoreUnavailableError
from app.http_policy import ApiError
from app.generation import ATTEMPT_SECONDS,OVERALL_SECONDS
from app.model import (ContextNotFound,ModelInputLimit,UnsupportedTopic,InvalidModelOutput,
                       ModelUnavailable,ModelTimeout,GenerationBusy)

ERRORS={ContextNotFound:'CONTEXT_NOT_FOUND',ModelInputLimit:'LIMIT_EXCEEDED',UnsupportedTopic:'UNSUPPORTED_TOPIC',InvalidModelOutput:'INVALID_MODEL_OUTPUT',ModelUnavailable:'MODEL_UNAVAILABLE',ModelTimeout:'UPSTREAM_TIMEOUT',GenerationBusy:'BUSY',StoreUnavailableError:'STORE_UNAVAILABLE'}


def parse_request(body:bytes)->tuple[UUID,str]:
    try:
        data=strict_json_loads(body)
        if type(data) is not dict or set(data)!={'context_id','prompt'} or any(type(v) is not str for v in data.values()):raise ValueError()
        context_id=UUID(data['context_id'])
        if context_id.version!=4 or str(context_id)!=data['context_id']:raise ValueError()
        topic=unicodedata.normalize('NFC',data['prompt'])
        if any(unicodedata.category(c) in {'Cf','Cs','Zl','Zp'} or (unicodedata.category(c)=='Cc' and c not in '\t\r\n') for c in topic):raise ValueError()
        topic=topic.strip()
        if not topic or len(topic)>500 or len(topic.split())>80:raise ValueError()
        return context_id,topic
    except (ValueError,TypeError,RecursionError) as exc:raise ApiError('INVALID_REQUEST') from exc


class GenerationRunner:
    def __init__(self,service,timeout_s=ATTEMPT_SECONDS):
        self.service=service
        self.slot=Lock()
        self.timeout_s=timeout_s

    async def run(self,context_id,topic):
        if not self.slot.acquire(blocking=False):raise ApiError('BUSY')
        deadline=time.monotonic()+min(self.timeout_s,OVERALL_SECONDS)
        def work():
            try:return self.service.generate(context_id,topic,deadline)
            finally:self.slot.release()
        try:future=asyncio.get_running_loop().run_in_executor(None,work)
        except BaseException:
            self.slot.release();raise
        # Observe late exceptions without returning late output. Shield prevents
        # cancellation of queued/running work; the worker itself owns the slot.
        def observe(done):
            if not done.cancelled():done.exception()
        future.add_done_callback(observe)
        try:
            return await asyncio.wait_for(asyncio.shield(future),max(0,deadline-time.monotonic()))
        except TimeoutError as exc:raise ApiError('UPSTREAM_TIMEOUT') from exc
        except tuple(ERRORS) as exc:raise ApiError(ERRORS[type(exc)]) from exc


async def generate_article(request:Request):
    context_id,topic=parse_request(await request.body())
    article=await request.app.state.generation_runner.run(context_id,topic)
    return JSONResponse(article.model_dump(mode='json'),headers={'X-Artifact-Mode':request.app.state.settings.artifact_mode})


def article_openapi(mode:str)->dict:
    return {'requestBody':{'required':True,'content':{'application/json':{'schema':{'type':'object','required':['context_id','prompt'],'additionalProperties':False,'properties':{'context_id':{'type':'string','format':'uuid'},'prompt':{'type':'string','maxLength':500}}}}}},'responses':{'200':{'description':f'Validated article, artifact mode: {mode}','headers':{'X-Artifact-Mode':{'schema':{'type':'string','enum':[mode]}}},'content':{'application/json':{'schema':{'type':'object','required':['headline','lead','body','call_to_action'],'additionalProperties':False,'properties':{'headline':{'type':'string'},'lead':{'type':'string'},'body':{'type':'array','items':{'type':'string'},'minItems':3,'maxItems':3},'call_to_action':{'type':'string'}}}}}}}}

import asyncio
import json
import time
from datetime import datetime,timedelta,timezone
from threading import Event
from uuid import uuid4
from dataclasses import replace
import pytest
from fastapi.testclient import TestClient
from app.main import create_app
from app.config import Settings
from app.domain import Context,Page,SourceDocument,StoreUnavailableError
from app.article_api import GenerationRunner
from app.generation import GenerationService
from app.http_policy import ApiError
from app.model import ModelResult,ModelTimeout,ModelUnavailable,InvalidModelOutput

ARTICLE={'headline':'Synthetic example','lead':' '.join(['word']*30),'body':[' '.join(['word']*60)]*3,'call_to_action':'Discuss a pilot'}
NOW=datetime.now(timezone.utc)
class Store:
    def __init__(self):
        self.c=Context(uuid4(),'test',SourceDocument('sender',(Page(1,'Synthetic sender.'),),'a'*64,'synthetic'),SourceDocument('receiver',(Page(1,'Synthetic receiver.'),),'b'*64,'synthetic'),NOW,NOW+timedelta(days=1));self.error=None;self.calls=0
    def purge_expired(self,now):return 0
    def get_active(self,id,scope,now):
        self.calls+=1
        if self.error:raise self.error
        return self.c if self.c and self.c.id==id and self.c.scope_id==scope and now<self.c.expires_at else None
class Model:
    def __init__(self):self.calls=[];self.error=None;self.result=ModelResult('complete',json.dumps({'status':'article','article':ARTICLE,'reason_code':None}));self.on_call=lambda:None
    def generate(self,request,timeout_s):
        self.calls.append(request);self.on_call()
        if self.error:raise self.error
        return self.result
@pytest.fixture
def rig():
    s,m=Store(),Model();app=create_app(Settings(app_mode='test',app_scope='test'),store=s,model=m)
    with TestClient(app,base_url='http://127.0.0.1') as c:yield c,s,m

def body(s):return {'context_id':str(s.c.id),'prompt':'Pilot'}
def error(r,status,code):
    assert r.status_code==status,r.text
    assert set(r.json())=={'error'} and set(r.json()['error'])=={'code','message','request_id'}
    assert r.json()['error']['code']==code
    assert r.json()['error']['request_id']==r.headers['X-Request-ID']
    assert r.headers['Cache-Control']=='no-store' and 'private diagnostic' not in r.text and 'X-Artifact-Mode' not in r.headers

def test_success_and_reuse(rig):
    c,s,m=rig
    for topic in ['Pilot','Another topic']:
        r=c.post('/articles',json=dict(body(s),prompt=topic))
        assert r.status_code==200,r.text
        assert r.json()==ARTICLE and r.headers['X-Artifact-Mode']=='synthetic' and r.headers['Cache-Control']=='no-store'
    assert len(m.calls)==2 and s.calls==4 and json.loads(m.calls[1].data)['topic']=='Another topic'

@pytest.mark.parametrize('change',[{'context_id':'bad'},{'context_id':4},{'context_id':'550E8400-E29B-41D4-A716-446655440000'},{'context_id':'550e8400-e29b-11d4-a716-446655440000'},{'prompt':None},{'prompt':'  '},{'prompt':'a'*501},{'prompt':'x '*81},{'prompt':'x\u200b'},{'model':'bad'}])
def test_bad_request_no_model(rig,change):
    c,s,m=rig;error(c.post('/articles',json=dict(body(s),**change)),422,'INVALID_REQUEST');assert not m.calls and s.calls==0

@pytest.mark.parametrize('payload',[b'{',b'[]',b'{}',b'{"context_id":"x","context_id":"y","prompt":"x"}',b'{"context_id":"x","prompt":NaN}',b'\xff'])
def test_malformed_json(rig,payload):
    c,s,m=rig;error(c.post('/articles',content=payload,headers={'content-type':'application/json'}),422,'INVALID_REQUEST');assert not m.calls

def test_unsupported_media(rig):
    c,s,m=rig;error(c.post('/articles',content=b'{}',headers={'content-type':'text/plain'}),415,'UNSUPPORTED_MEDIA_TYPE');assert not m.calls

def test_json_body_limit(rig):
    c,s,m=rig;error(c.post('/articles',content=b'x'*16385,headers={'content-type':'application/json'}),413,'LIMIT_EXCEEDED');assert not m.calls

def test_chunked_body_limit(rig):
    c,s,m=rig;error(c.post('/articles',content=iter([b'x'*8192,b'x'*8193]),headers={'content-type':'application/json'}),413,'LIMIT_EXCEEDED');assert not m.calls

@pytest.mark.parametrize('which',['absent','scope','expired'])
def test_not_found_before_model(rig,which):
    c,s,m=rig;data=body(s)
    if which=='absent':data['context_id']=str(uuid4())
    elif which=='scope':s.c=replace(s.c,scope_id='other')
    else:s.c=replace(s.c,expires_at=NOW)
    error(c.post('/articles',json=data),404,'CONTEXT_NOT_FOUND');assert not m.calls

@pytest.mark.parametrize('exc,status,code',[(ModelTimeout('private diagnostic'),504,'UPSTREAM_TIMEOUT'),(ModelUnavailable('private diagnostic'),503,'MODEL_UNAVAILABLE'),(InvalidModelOutput('private diagnostic'),502,'INVALID_MODEL_OUTPUT')])
def test_model_errors(rig,exc,status,code):
    c,s,m=rig;m.error=exc;error(c.post('/articles',json=body(s)),status,code);assert len(m.calls)==1

def test_store_failure(rig):
    c,s,m=rig;s.error=StoreUnavailableError('private diagnostic');error(c.post('/articles',json=body(s)),503,'STORE_UNAVAILABLE');assert not m.calls

def test_expired_after_generation(rig):
    c,s,m=rig;m.on_call=lambda:setattr(s,'c',replace(s.c,expires_at=NOW));error(c.post('/articles',json=body(s)),404,'CONTEXT_NOT_FOUND');assert len(m.calls)==1

def test_unsupported(rig):
    c,s,m=rig;m.result=ModelResult('complete',json.dumps({'status':'unsupported_topic','article':None,'reason_code':'essential_premise_unsupported'}));error(c.post('/articles',json=body(s)),422,'UNSUPPORTED_TOPIC')

def test_invalid_model_output(rig):
    c,s,m=rig;m.result=ModelResult('complete','{"private diagnostic":1}');error(c.post('/articles',json=body(s)),502,'INVALID_MODEL_OUTPUT')

def test_model_input_budget(rig):
    c,s,m=rig;s.c=replace(s.c,sender=replace(s.c.sender,pages=(Page(1,'界'*12000),)));error(c.post('/articles',json=body(s)),413,'LIMIT_EXCEEDED');assert not m.calls

def test_default_offline_no_model():
    s=Store()
    with TestClient(create_app(Settings(app_mode='test',app_scope='test'),store=s),base_url='http://127.0.0.1') as c:
        error(c.post('/articles',json=body(s)),503,'MODEL_UNAVAILABLE')

def test_dev_rejects_model_injection():
    with pytest.raises(ValueError):create_app(Settings(app_mode='dev'),model=Model())

def test_timeout_keeps_worker_slot_until_completion():
    async def check():
        s,m=Store(),Model();started,release=Event(),Event()
        def block():started.set();assert release.wait(5)
        m.on_call=block
        runner=GenerationRunner(GenerationService(s,m,'test'),timeout_s=.12)
        try:
            with pytest.raises(ApiError) as timeout:await runner.run(s.c.id,'Pilot')
            assert timeout.value.code=='UPSTREAM_TIMEOUT' and started.is_set() and runner.slot.locked()
            with pytest.raises(ApiError) as busy:await runner.run(s.c.id,'Pilot')
            assert busy.value.code=='BUSY' and len(m.calls)==1
        finally:release.set()
        for _ in range(200):
            if not runner.slot.locked():break
            await asyncio.sleep(.01)
        assert not runner.slot.locked()
        m.on_call=lambda:None;runner.timeout_s=2
        assert (await runner.run(s.c.id,'Pilot')).model_dump(mode='json')==ARTICLE
    asyncio.run(check())

@pytest.mark.parametrize('topic',['a'*500,' '.join(['word']*80),'  Cafe\u0301  '])
def test_prompt_boundary_and_normalization(rig,topic):
    import unicodedata
    c,s,m=rig;r=c.post('/articles',json=dict(body(s),prompt=topic))
    assert r.status_code==200,r.text
    assert json.loads(m.calls[0].data)['topic']==unicodedata.normalize('NFC',topic).strip()

def test_no_external_adapter_in_offline_composition():
    from app.adapters.openai_responses import OpenAIResponsesAdapter
    with pytest.raises(ValueError):create_app(Settings(app_mode='test'),model=OpenAIResponsesAdapter(None))

def test_synthetic_fixture_extraction():
    from pathlib import Path
    import pdfplumber
    from app.synthetic_demo import SENDER_TEXT,RECEIVER_TEXT
    fixtures=Path(__file__).resolve().parents[1]/'fixtures'/'synthetic'
    for role,expected in [('sender',SENDER_TEXT),('receiver',RECEIVER_TEXT)]:
        with pdfplumber.open(fixtures/f'{role}.pdf') as pdf:
            assert len(pdf.pages)==1 and pdf.pages[0].extract_text()==expected

"""Deterministic E3 tests; never call a provider."""
from copy import deepcopy
import json
from datetime import datetime, timezone, timedelta
from uuid import uuid4
import pytest
from app.domain import Context, SourceDocument, Page
from app.model import (build_request, ModelResult, InvalidModelOutput, UnsupportedTopic,
                       ModelUnavailable, ModelTimeout, ModelInputLimit, response_parameters)
from app.e3 import run_e3, REPAIR, VERIFY, INITIAL, inspect_candidate, guarded_request
from app.synthetic_demo import ARTICLE, SENDER_TEXT, RECEIVER_TEXT

@pytest.fixture
def base():
    now=datetime(2026,1,1,tzinfo=timezone.utc)
    c=Context(uuid4(),'test',SourceDocument('sender',(Page(1,SENDER_TEXT),),'a'*64,'synthetic'),
              SourceDocument('receiver',(Page(1,RECEIVER_TEXT),),'b'*64,'synthetic'),now,now+timedelta(days=1))
    return build_request(c,'Inventory planning',policy_version=INITIAL)

def payload(x):return ModelResult('complete',json.dumps(x))
def candidate(article=ARTICLE):return payload({'status':'article','article':article,'reason_code':None})
def short():return candidate(dict(ARTICLE,body=['Short paragraph.']*3))
def rejected():return payload({'status':'unsupported_topic','article':None,'reason_code':'unsafe_or_irrelevant_request'})
def audit():
    return {'topic_status':'eligible','claims':[
        {'claim':'Sender provides inventory planning and demand forecasting services.',
         'article_excerpt':'Northfield Analytics provides inventory planning and demand forecasting services.',
         'status':'supported','evidence':[{'role':'sender','page_number':1,'excerpt':'Northfield provides inventory planning and demand forecasting services.'}]},
        {'claim':'Receiver operates distribution centers and manages customer inventory.',
         'article_excerpt':'Harborline Distribution operates distribution centers and manages inventory for customers.',
         'status':'supported','evidence':[{'role':'receiver','page_number':1,'excerpt':'Harborline operates distribution centers and manages inventory for customers.'}]}],
         'proposals_ok':True,'roles_ok':True,'topic_relevant':True}
class Script:
    def __init__(self,*responses): self.responses=list(responses); self.requests=[]
    def generate(self,req,timeout_s):
        assert 0<timeout_s<=25
        self.requests.append(req)
        result=self.responses.pop(0)
        if isinstance(result,Exception):raise result
        return result
    @property
    def stages(self):return [r.policy_version for r in self.requests]
def run(base,model):return run_e3(base,model,120,monotonic=lambda:0)

def test_first_pass(base):
    m=Script(candidate(),payload(audit())); assert run(base,m).model_dump(mode='json')==ARTICLE
    assert m.stages==[INITIAL,VERIFY]
    data=json.loads(m.requests[1].data); assert data['sources']==json.loads(base.data)['sources']
    assert data['candidate']==ARTICLE and data['topic']=='Inventory planning'

def test_structural_repair(base):
    m=Script(short(),candidate(),payload(audit())); assert run(base,m).model_dump(mode='json')==ARTICLE
    assert m.stages==[INITIAL,REPAIR,VERIFY]
    d=json.loads(m.requests[1].data); assert d['sources']==json.loads(base.data)['sources']
    assert d['feedback']=={'issues':['body_total_word_count'],'measured_word_counts':{'headline':6,'lead':31,'body_total':6,'call_to_action':6}}
    assert 'candidate' not in d

def test_semantic_repair_four_calls(base):
    a=audit();a['proposals_ok']=False
    m=Script(candidate(),payload(a),candidate(),payload(audit()));run(base,m)
    assert m.stages==[INITIAL,VERIFY,REPAIR,VERIFY]
    assert json.loads(m.requests[2].data)['feedback']=={'issues':['proposals_ok_failed']}

def test_repair_exhausted(base):
    m=Script(short(),short());
    with pytest.raises(InvalidModelOutput):run(base,m)
    assert m.stages==[INITIAL,REPAIR]

def test_semantic_failure_after_structural_repair(base):
    a=audit();a['roles_ok']=False;m=Script(short(),candidate(),payload(a))
    with pytest.raises(InvalidModelOutput):run(base,m)
    assert m.stages==[INITIAL,REPAIR,VERIFY]

def test_semantic_failure_after_semantic_repair(base):
    a=audit();a['topic_relevant']=False;m=Script(candidate(),payload(a),candidate(),payload(a))
    with pytest.raises(InvalidModelOutput):run(base,m)
    assert m.stages==[INITIAL,VERIFY,REPAIR,VERIFY]

@pytest.mark.parametrize('bad',[ModelResult('refused'),ModelResult('incomplete'),ModelResult('complete','{"bad":1}'),ModelResult('complete','{"status":"article","status":"article"}'),candidate(dict(ARTICLE,body=['<b>bad</b>']*3)),candidate(dict(ARTICLE,body=['one','two'])),candidate(dict(ARTICLE,lead=42))])
def test_unsafe_to_repair(base,bad):
    m=Script(bad)
    with pytest.raises(InvalidModelOutput):run(base,m)
    assert m.stages==[INITIAL]

def test_unsupported_no_repair(base):
    m=Script(rejected())
    with pytest.raises(UnsupportedTopic):run(base,m)
    assert m.stages==[INITIAL]

def test_verifier_rejects_original_topic(base):
    a=audit();a['topic_status']='unsafe_or_irrelevant_request';m=Script(candidate(),payload(a))
    with pytest.raises(UnsupportedTopic):run(base,m)
    assert m.stages==[INITIAL,VERIFY]

@pytest.mark.parametrize('defect',['empty','bad_quote','bad_role','bad_page','bool_page','bad_excerpt','missing_evidence','extra','bad_label','bad_flag'])
def test_malformed_verifier_fails_closed(base,defect):
    a=audit();c=a['claims'][0];ref=c['evidence'][0]
    if defect=='empty':a['claims']=[]
    elif defect=='bad_quote':ref['excerpt']='invented'
    elif defect=='bad_role':ref['role']='receiver'
    elif defect=='bad_page':ref['page_number']=2
    elif defect=='bool_page':ref['page_number']=True
    elif defect=='bad_excerpt':c['article_excerpt']='not in article'
    elif defect=='missing_evidence':c['evidence']=[]
    elif defect=='extra':a['unrequested']='field'
    elif defect=='bad_label':c['status']='probably'
    elif defect=='bad_flag':a['roles_ok']=1
    m=Script(candidate(),payload(a))
    with pytest.raises(InvalidModelOutput):run(base,m)
    assert m.stages==[INITIAL,VERIFY]

@pytest.mark.parametrize('label',['unsupported','contradicted','unclear'])
def test_non_supported_claim_triggers_bounded_repair(base,label):
    a=audit();a['claims'][0]['status']=label;m=Script(candidate(),payload(a),candidate(),payload(audit()))
    run(base,m);assert m.stages==[INITIAL,VERIFY,REPAIR,VERIFY]
    assert 'non_supported_claim' in json.loads(m.requests[2].data)['feedback']['issues']

def test_role_coverage(base):
    a=audit();a['claims'].pop();m=Script(candidate(),payload(a),candidate(),payload(audit()))
    run(base,m);assert json.loads(m.requests[2].data)['feedback']['issues']==['insufficient_role_evidence']

@pytest.mark.parametrize('error',[ModelUnavailable('offline'),ModelTimeout('late')])
def test_transport_failure_no_retry(base,error):
    m=Script(candidate(),error)
    with pytest.raises(type(error)):run(base,m)
    assert m.stages==[INITIAL,VERIFY]

def test_deadline_before_dispatch(base):
    m=Script()
    with pytest.raises(ModelTimeout):run_e3(base,m,0,monotonic=lambda:0)
    assert m.requests==[]

def test_late_response(base):
    ticks=[0]
    class Late(Script):
        def generate(self,req,timeout_s):
            value=super().generate(req,timeout_s);ticks[0]=26;return value
    m=Late(candidate())
    with pytest.raises(ModelTimeout):run_e3(base,m,120,monotonic=lambda:ticks[0])
    assert m.stages==[INITIAL]

def test_budget_guard(base):
    with pytest.raises(ModelInputLimit):guarded_request(base,VERIFY,{'candidate':'界'*8000})

@pytest.mark.parametrize('stage',[REPAIR,VERIFY])
def test_wire_safety(base,stage):
    r=guarded_request(base,stage,{'feedback':{'issues':['body_total_word_count']}} if stage==REPAIR else {'candidate':ARTICLE})
    p=response_parameters(r);assert p['store'] is False and p['tools']==[] and p['tool_choice']=='none'
    assert p['max_output_tokens']==2000 and p['truncation']=='disabled' and p['text']['format']['strict'] is True

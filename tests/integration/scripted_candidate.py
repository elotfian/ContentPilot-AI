"""Scripted stand-in for the provider in experimental-mode tests. Not a model."""
import json

from app.model import ModelResult, Usage
from app.synthetic_demo import ARTICLE, TOPIC

SENDER_REF = {'role': 'sender', 'page_number': 1,
              'excerpt': 'Northfield provides inventory planning and demand forecasting services.'}
RECEIVER_REF = {'role': 'receiver', 'page_number': 1, 'excerpt': 'Harborline operates distribution centers'}


def generation(**changes):
    return {'status': 'article', 'article': {**ARTICLE, **changes}, 'reason_code': None}


def rejection():
    return {'status': 'unsupported_topic', 'article': None, 'reason_code': 'essential_premise_unsupported'}


def short():
    return generation(body=['Short paragraph here.'] * 3)


def accepting_audit(request):
    """Cover every span in the request; the second and third span carry the facts."""
    units = []
    for span in json.loads(request.data)['candidate']['spans']:
        unit = {'id': span['id'], 'kind': 'content', 'facts': [], 'proposals': []}
        if span['id'] in (1, 2):
            unit['facts'] = [{'claim': 'Documented fact.', 'excerpt': span['text'], 'status': 'supported',
                              'evidence': [RECEIVER_REF if span['id'] == 1 else SENDER_REF]}]
        else:
            unit['proposals'] = [{'excerpt': span['text'], 'status': 'compatible',
                                  'evidence': [SENDER_REF, RECEIVER_REF]}]
        units.append(unit)
    return {'topic_status': 'eligible', 'units': units, 'roles_ok': True, 'topic_relevant': True}


def negative_audit(request):
    return {**accepting_audit(request), 'roles_ok': False}


def rejecting_audit(request):
    return {'topic_status': 'essential_premise_unsupported', 'units': [], 'roles_ok': False,
            'topic_relevant': False}


class ScriptedCandidate:
    """Play the given responses in order, or accept the fixture topic when none are given."""
    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []
        self.on_call = lambda number: None

    @property
    def stages(self):
        return [request.policy_version for request in self.requests]

    def generate(self, request, timeout_s):
        self.requests.append(request)
        self.on_call(len(self.requests))
        if self.responses:
            response = self.responses.pop(0)
        elif request.policy_version == 'e3-verify-v2':
            response = accepting_audit
        else:
            response = generation() if json.loads(request.data)['topic'] == TOPIC else rejection()
        if isinstance(response, Exception):
            raise response
        if isinstance(response, ModelResult):
            return response
        payload = response(request) if callable(response) else response
        return ModelResult('complete', json.dumps(payload), Usage(11, 7), 'scripted-candidate')

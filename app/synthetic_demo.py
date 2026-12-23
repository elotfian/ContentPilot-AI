"""Explicit scripted demo; not an LLM and never a fallback for real profiles."""
import json
from pathlib import Path
from app.article import Article
from app.model import ModelResult

SENDER_TEXT = 'Fictional company: Northfield Analytics.\nNorthfield provides inventory planning and demand forecasting services.'
RECEIVER_TEXT = 'Fictional company: Harborline Distribution.\nHarborline operates distribution centers and manages inventory for customers.'
TOPIC = 'Inventory planning'
ARTICLE = {
    'headline':'Explore inventory planning with Northfield Analytics',
    'lead':('Harborline Distribution operates distribution centers and manages inventory for customers. '
            'Northfield Analytics provides inventory planning and demand forecasting services. '
            'Together, these areas suggest an opportunity to explore a focused planning pilot.'),
    'body':[
        ('A starting point could be a discussion about how inventory planning decisions are made across the distribution centers. '
         'Northfield could review the information Harborline is willing to share and identify a suitable planning question. '
         'The aim would be to agree on a manageable scope and determine whether an inventory planning approach fits the situation before committing to any implementation. '
         'The discussion could also clarify what a useful pilot would look like for Harborline.'),
        ('A pilot could examine how available inventory and demand information might inform replenishment decisions. '
         'The teams could agree on which data to use, which assumptions to test and how to assess the findings. '
         'This would be an exploratory exercise rather than a promise of performance improvement. '
         'Any recommendation would depend on the quality of the information and the results of the assessment.'),
        ('If the initial assessment identifies a relevant opportunity, Northfield and Harborline could discuss a small next step. '
         'They could define practical evaluation criteria together and consider how a proposed planning approach might fit existing operations. '
         'The decision to proceed would remain with Harborline, based on the findings, available resources and the value of further investigation.'),
    ],
    'call_to_action':'Discuss a focused inventory planning pilot.',
}

class ScriptedDemoModel:
    synthetic_only=True  # create_app refuses to label this text experimental

    def generate(self,request,timeout_s):
        data=json.loads(request.data)
        expected=[{'role':'sender','pages':[{'page_number':1,'text':SENDER_TEXT}]},
                  {'role':'receiver','pages':[{'page_number':1,'text':RECEIVER_TEXT}]}]
        if data['sources']==expected and data['topic'].casefold()==TOPIC.casefold():
            article=Article.model_validate(ARTICLE).model_dump(mode='json')
            envelope={'status':'article','article':article,'reason_code':None}
        else:
            envelope={'status':'unsupported_topic','article':None,'reason_code':'essential_premise_unsupported'}
        return ModelResult('complete',json.dumps(envelope),model_id='scripted-fixture-v1')


def create_synthetic_app():
    from app.adapters.sqlite_store import SQLiteContextStore
    from app.config import Settings
    from app.main import create_app
    # Explicit separate entry point; no external processing and no release DB.
    settings=Settings.from_env()
    if settings.app_mode!='test':raise ValueError('Synthetic demo requires APP_MODE=test.')
    if settings.artifact_mode!='synthetic':raise ValueError('Synthetic demo does not accept GENERATION_POLICY.')
    settings=Settings(app_mode='test',app_scope='synthetic-demo',context_ttl_seconds=settings.context_ttl_seconds)
    store=SQLiteContextStore(Path('private/runtime/contexts-synthetic.sqlite3'))
    return create_app(settings,store=store,model=ScriptedDemoModel())

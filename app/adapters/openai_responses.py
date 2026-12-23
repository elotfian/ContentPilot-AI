"""SDK adapter. The application refuses it while external processing is disabled.
Only an explicitly supplied client; no automatic API key reading or fallback.
"""
from json import JSONDecodeError
from time import monotonic
from app.model import (ModelResult,Usage,ModelTimeout,ModelUnavailable,InvalidModelOutput,
    MODEL_ID,response_parameters,MAX_OUTPUT_BYTES)


def decode_response(response,elapsed_ms):
    usage=getattr(response,'usage',None)
    measured=Usage(getattr(usage,'input_tokens',None),getattr(usage,'output_tokens',None)) if usage is not None else None
    def result(status,payload=None):return ModelResult(status,payload,measured,getattr(response,'model',None),elapsed_ms)
    if getattr(response,'model',None)!=MODEL_ID:raise InvalidModelOutput('Unexpected model snapshot.')
    if response.status!='completed':return result('incomplete')
    messages=[]
    for item in response.output:
        if item.type=='reasoning':continue
        if item.type!='message' or getattr(item,'role',None)!='assistant':raise InvalidModelOutput('Unexpected output item.')
        if getattr(item,'status',None)!='completed':return result('incomplete')
        for part in item.content:
            if part.type=='refusal':return result('refused')
            if part.type!='output_text' or type(part.text) is not str:raise InvalidModelOutput('Unexpected output content.')
            messages.append(part.text)
    if len(messages)!=1 or len(messages[0].encode('utf-8'))>MAX_OUTPUT_BYTES:raise InvalidModelOutput('Missing or ambiguous structured output.')
    return result('complete',messages[0])


class OpenAIResponsesAdapter:
    requires_external_processing = True
    def __init__(self,client):self.client=client

    def generate(self,request,timeout_s):
        # Import only on explicit use; SDK installation/transport test is separate.
        import openai
        start=monotonic()
        try:
            response=self.client.with_options(max_retries=0,timeout=timeout_s).responses.create(**response_parameters(request))
        except openai.APITimeoutError as exc:
            raise ModelTimeout('Provider timeout.') from exc
        except openai.APIError as exc:
            raise ModelUnavailable('Provider request failed.') from exc
        except (JSONDecodeError, UnicodeDecodeError, RecursionError) as exc:
            # The SDK does not wrap decoding failures of a successful HTTP response.
            # Extremely nested JSON fails with RecursionError.
            raise InvalidModelOutput('Undecodable provider response.') from exc
        try:
            return decode_response(response,int((monotonic()-start)*1000))
        except (AttributeError, TypeError, UnicodeError) as exc:
            raise InvalidModelOutput('Invalid provider response.') from exc

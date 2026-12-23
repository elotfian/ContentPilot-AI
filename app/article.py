"""Independent article structure validation; not a factuality verifier."""
import json
import re
import unicodedata
from pydantic import BaseModel, ConfigDict, field_validator, model_validator

MAX_FIELD_CHARS=4000
MAX_ARTICLE_CHARS=12000
# Conservative detector, not a complete markup grammar.
MARKUP=re.compile(r"```|~~~|\*\*|__|<\s*/?\s*[A-Za-z][^>]*>|<!--|!?\[[^\]]*\]\([^)]*\)|^\s*(?:#{1,6}\s|>\s|[-*+]\s|\d+\.\s)")


def normalize_field(value: str) -> str:
    value=unicodedata.normalize("NFC",value)
    if len(value)>MAX_FIELD_CHARS:
        raise ValueError("Field character limit exceeded.")
    for char in value:
        if char in "\r\n\v\f\x85\x1c\x1d\x1e" or unicodedata.category(char) in {"Zl","Zp","Cf","Cs"} or (unicodedata.category(char)=="Cc" and char!="\t"):
            raise ValueError("Forbidden line break or control character.")
    if MARKUP.search(value):
        raise ValueError("Obvious markup is not permitted.")
    value=" ".join(value.split())
    if not value or any(not any(c.isalnum() for c in token) for token in value.split()):
        raise ValueError("Empty field or non-word token.")
    return value


def count_words(text: str) -> int:
    return len(text.split())


class Article(BaseModel):
    model_config=ConfigDict(strict=True, extra="forbid", frozen=True)
    headline: str
    lead: str
    body: tuple[str,str,str]
    call_to_action: str

    @field_validator("body",mode="before")
    @classmethod
    def validate_body(cls,value):
        if type(value) is not list or len(value)!=3 or any(type(item) is not str for item in value):
            raise ValueError("Body must be a JSON list of exactly three strings.")
        return tuple(value)

    @field_validator("headline","lead","call_to_action")
    @classmethod
    def normalize_text(cls,value):
        return normalize_field(value)

    @field_validator("body")
    @classmethod
    def normalize_body(cls,value):
        return tuple(normalize_field(item) for item in value)

    @model_validator(mode="after")
    def enforce_limits(self):
        checks=((count_words(self.headline),1,10),(count_words(self.lead),30,50),
                (sum(map(count_words,self.body)),180,250),(count_words(self.call_to_action),1,15))
        if any(not low<=actual<=high for actual,low,high in checks):
            raise ValueError("Article word count outside required range.")
        if sum(map(len,(self.headline,self.lead,*self.body,self.call_to_action)))>MAX_ARTICLE_CHARS:
            raise ValueError("Article character limit exceeded.")
        return self


def strict_json_loads(data: bytes | str):
    """Reject duplicate keys at any depth and nonstandard JSON constants."""
    def pairs(items):
        result={}
        for key,value in items:
            if key in result:
                raise ValueError("Duplicate JSON key.")
            result[key]=value
        return result
    def constant(_):
        raise ValueError("Nonstandard JSON constant.")
    if isinstance(data,bytes):
        data=data.decode("utf-8",errors="strict")
    return json.loads(data,object_pairs_hook=pairs,parse_constant=constant)

"""B1 structural boundary tests; synthetic content, not a grounding evaluation."""
import json
import pytest
from pydantic import ValidationError
from app.article import Article, strict_json_loads, count_words


def words(n): return " ".join(["word"]*n)
def valid(): return {"headline":words(5),"lead":words(40),"body":[words(60)]*3,"call_to_action":words(5)}

@pytest.mark.parametrize("field,n,ok",[("headline",0,False),("headline",1,True),("headline",10,True),("headline",11,False),("lead",29,False),("lead",30,True),("lead",50,True),("lead",51,False),("call_to_action",0,False),("call_to_action",1,True),("call_to_action",15,True),("call_to_action",16,False)])
def test_field_bounds(field,n,ok):
    data=valid();data[field]=words(n)
    if ok: assert count_words(getattr(Article.model_validate(data),field))==n
    else:
        with pytest.raises(ValidationError): Article.model_validate(data)

@pytest.mark.parametrize("total,ok",[(179,False),(180,True),(250,True),(251,False)])
def test_body_total(total,ok):
    data=valid();data["body"]=[words(60),words(60),words(total-120)]
    if ok: assert sum(map(count_words,Article.model_validate(data).body))==total
    else:
        with pytest.raises(ValidationError): Article.model_validate(data)

@pytest.mark.parametrize("body",[[words(90)]*2,[words(45)]*4,[words(90),"",words(90)],(words(60),)*3,[words(90),1,words(90)],"not a list"])
def test_body_type_shape(body):
    data=valid();data["body"]=body
    with pytest.raises(ValidationError): Article.model_validate(data)

@pytest.mark.parametrize("headline",[1,None,True,"a\nb","a\rb","a\u2028b","a\u2029b","a\u200bb","a\x00b","a\ud800b","word !!!","<b>word</b>","**word**","# word","```word```","[word](url)","a"*4001])
def test_invalid_fields(headline):
    data=valid();data["headline"]=headline
    with pytest.raises(ValidationError): Article.model_validate(data)


def test_normalization_and_list_output():
    data=valid();data["headline"]="  Cafe\u0301\t AI-enabled\u00a0don't  "
    article=Article.model_validate(data)
    assert article.headline=="Café AI-enabled don't" and count_words(article.headline)==3
    assert type(article.body) is tuple
    assert type(article.model_dump(mode="json")["body"]) is list
    assert json.loads(article.model_dump_json())["body"]==data["body"]


def test_missing_extra_fields():
    for data in ({**valid(),"extra":"no"},{k:v for k,v in valid().items() if k!="lead"}):
        with pytest.raises(ValidationError): Article.model_validate(data)

@pytest.mark.parametrize("raw",[b'{"a":1,"a":2}',b'{"a":{"b":1,"b":2}}',b'{"a":NaN}',b'{"a":Infinity}',b'{"a":}',b'\xff'])
def test_invalid_json(raw):
    with pytest.raises(ValueError): strict_json_loads(raw)


def test_aggregate_character_limit():
    data=valid();data["body"]=[" ".join(["a"*64]*60)]*3;data["lead"]=" ".join(["b"*30]*40)
    with pytest.raises(ValidationError): Article.model_validate(data)


def test_exact_field_char_limit():
    data=valid();data["headline"]="a"*4000
    assert len(Article.model_validate(data).headline)==4000

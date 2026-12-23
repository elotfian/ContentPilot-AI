"""Replay of recorded synthetic model outputs; structure only, not grounding."""
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.article import Article
from app.generation import decode_envelope
from app.model import InvalidModelOutput, ModelResult

FIXTURE = Path(__file__).resolve().parents[1] / 'fixtures' / 'synthetic' / 'recorded_candidates.json'


@pytest.fixture(scope='module')
def recorded():
    return json.loads(FIXTURE.read_text(encoding='utf-8'))


def body_words(envelope):
    return [len(paragraph.split()) for paragraph in envelope['article']['body']]


def complete(envelope):
    return ModelResult('complete', json.dumps(envelope))


def test_recorded_short_body_rejected(recorded):
    envelope = recorded['short_body']
    assert body_words(envelope) == [56, 53, 50]
    with pytest.raises(ValidationError, match='word count outside required range'):
        Article.model_validate(envelope['article'])
    with pytest.raises(InvalidModelOutput):
        decode_envelope(complete(envelope))


def test_recorded_four_paragraphs_rejected(recorded):
    envelope = recorded['four_paragraphs']
    assert body_words(envelope) == [52, 60, 50, 7]
    # Rejected for cardinality, before any word-count check.
    with pytest.raises(ValidationError, match='exactly three strings') as caught:
        Article.model_validate(envelope['article'])
    assert [error['loc'] for error in caught.value.errors()] == [('body',)]
    with pytest.raises(InvalidModelOutput):
        decode_envelope(complete(envelope))


def test_recorded_valid_structure_accepted(recorded):
    envelope = recorded['structurally_valid']
    assert body_words(envelope) == [72, 75, 70]
    assert Article.model_validate(envelope['article']).model_dump(mode='json') == envelope['article']
    assert decode_envelope(complete(envelope)).model_dump(mode='json') == envelope['article']

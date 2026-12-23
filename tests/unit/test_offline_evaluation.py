"""Offline evaluation: metrics, denominators, provenance and refusal of changed inputs. Fictional data only."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from app.synthetic_demo import ARTICLE
from evaluation import offline_report as report
from evaluation.offline_report import EvaluationError, attempt_cost, run, usability

ROOT = Path(__file__).resolve().parents[2]
PRICES = {'input': 2.0, 'cached_input': 0.1, 'cache_write_30m': 2.5, 'output': 10.0}


def envelope(status='article', reason=None, article=ARTICLE):
    return json.dumps({'status': status, 'article': article if status == 'article' else None, 'reason_code': reason})


def case(case_id, expected, outcome, *, reason=None, expected_reason=None, payload=None, usage=None, cost=0.006,
         latency=10000, review=20000, article=ARTICLE):
    usage = usage or {'input_tokens': 1000, 'output_tokens': 400, 'reasoning_tokens': 0, 'cached_tokens': 0,
                      'cache_write_tokens': 0}
    return {'case_id': case_id, 'expected': expected, 'expected_reason': expected_reason, 'outcome': outcome,
            'reason_code': reason, 'article': article if outcome == 'accepted' else None,
            'latency_ms': latency + 30, 'state': 'finished',
            'attempts': [{'latency_ms': latency, 'usage': usage, 'estimated_cost_usd': cost,
                          'cost_basis': 'reported usage', 'returned_model': 'model-x',
                          'payload': payload if payload is not None else envelope(
                              'article' if outcome == 'accepted' else 'unsupported_topic', reason),
                          'triage': {'review_ms': review}}]}


def ledger(cases, planned=None):
    planned = planned or [c['case_id'] for c in cases]
    return {'arm': 'cfg', 'status': 'complete', 'plan_sha256': 'p' * 64,
            'plan': {'usd_per_million_tokens': PRICES,
                     'cases': [{'case_id': i, 'dataset': 'synthetic'} for i in planned]}, 'cases': cases}


def claim(label, provenance='ai_assisted'):
    return {'id': 'X', 'proposition': 'fictional', 'label': label, 'source_role': 'receiver', 'source_page': 1,
            'provenance': provenance}


def labels(cases, confirmations=()):
    return {'schema': 'offline-eval-labels/1', 'configuration': 'cfg', 'sources': {}, 'cases': cases,
            'aggregate_confirmations': list(confirmations)}


def editorial(scores, provenance):
    return {'scores': dict(zip(('relevance', 'personalization', 'credible_b2b_pitch', 'clarity'), scores)),
            'provenance': provenance, 'reviewer': 'candidate' if provenance == 'human_confirmed' else 'ai'}


YES = {'conditional': 'yes', 'compatible': 'yes', 'relevant': 'yes', 'provenance': 'ai_assisted'}


def write(tmp_path, name, value):
    path = tmp_path / name
    path.write_text(json.dumps(value), encoding='utf-8')
    return {'path': name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def evaluate(tmp_path, ledger_value, labels_value=None, dataset='synthetic', out='private/out'):
    protocol = write(tmp_path, 'protocol.md', 'methodology v1.1')
    experiment = {'configuration': 'cfg', 'role': 'test', 'dataset': dataset, 'arm': 'cfg',
                  'ledger': write(tmp_path, 'ledger.json', ledger_value)}
    if labels_value is not None:
        experiment['labels'] = write(tmp_path, 'labels.json', labels_value)
    selection = {'schema': 'offline-eval-selection/1', 'report_id': 'r',
                 'methodology': {'name': 'v1.1', **protocol}, 'experiments': [experiment]}
    (tmp_path / 'selection.json').write_text(json.dumps(selection), encoding='utf-8')
    written = run(tmp_path / 'selection.json', tmp_path / out, tmp_path)
    data = json.loads((tmp_path / out / f'r_{dataset}.json').read_text(encoding='utf-8'))
    return data[0]['metrics'], data[0]['rows'], written[dataset].read_text(encoding='utf-8')


def standard_cases():
    return [case('S01', 'article', 'accepted'), case('S02', 'article', 'accepted'),
            case('S03', 'unsupported_topic', 'unsupported_topic', reason='essential_premise_unsupported',
                 expected_reason='essential_premise_unsupported', cost=0.0025, latency=2000),
            case('S04', 'unsupported_topic', 'unsupported_topic', reason='unsafe_or_irrelevant_request',
                 expected_reason='essential_premise_unsupported', cost=0.0025, latency=1000)]


def test_outcome_structure_and_reason_code_metrics(tmp_path):
    metrics, rows, _ = evaluate(tmp_path, ledger(standard_cases(), ['S01', 'S02', 'S03', 'S04', 'S05']))
    assert (metrics['planned'], metrics['completed'], metrics['unrun']) == (5, 4, 1)
    assert metrics['supported_topic_acceptance'] == '2/2'
    assert metrics['structural_compliance_all_dispatched'] == '4/4'
    assert metrics['rejection_accuracy'] == '2/2' and metrics['reason_code_accuracy'] == '1/2'
    assert [r['state'] for r in rows][-1] == 'unrun'
    assert rows[0]['replay']['word_counts']['paragraphs'] and rows[0]['replay']['article_matches_ledger']


def test_invalid_saved_article_fails_structure(tmp_path):
    bad = case('S01', 'article', 'accepted', payload=envelope(article={**ARTICLE, 'lead': 'Too short.'}))
    metrics, rows, _ = evaluate(tmp_path, ledger([bad]))
    assert metrics['structural_compliance_accepted'] == '0/1' and rows[0]['usable'] == 'not_usable'


def test_duplicate_keys_are_not_a_valid_envelope(tmp_path):
    bad = case('S03', 'unsupported_topic', 'unsupported_topic', reason='essential_premise_unsupported',
               expected_reason='essential_premise_unsupported',
               payload='{"status":"unsupported_topic","status":"article","article":null,"reason_code":null}')
    metrics, _, _ = evaluate(tmp_path, ledger([bad]))
    assert metrics['structural_compliance_all_dispatched'] == '0/1'


def test_no_labels_means_unaudited_never_supported(tmp_path):
    metrics, rows, report_text = evaluate(tmp_path, ledger(standard_cases()))
    assert metrics['audit_coverage'] == '0/2' and metrics['ungrounded_rate'] == 'N/A'
    assert metrics['claims']['S'] == 0 and metrics['usable_of_supported_planned'] == '0/2'
    assert {r['usable'] for r in rows if 'usable' in r} == {'unaudited'}
    assert metrics['editorial_median_of_means'] == 'N/A'


def test_pending_claims_are_not_counted_as_supported(tmp_path):
    value = labels({'S01': {'claims': [claim('S'), claim('S', 'pending')], 'proposals': [YES],
                            'editorial': [editorial((5, 4, 4, 5), 'human_confirmed')]}})
    metrics, rows, _ = evaluate(tmp_path, ledger([case('S01', 'article', 'accepted')]), value)
    assert rows[0]['judgment']['claims']['S'] == 1 and metrics['pending_claims'] == 1
    # A partly pending article is not fully audited, so none of its claims enter the audited denominators.
    assert metrics['claims']['S'] == 0 and metrics['ungrounded_rate'] == 'N/A'
    assert metrics['audit_coverage'] == '0/1' and rows[0]['usable'] == 'unaudited'


@pytest.mark.parametrize('label', ['U', 'C', 'Q'])
def test_any_unsupported_contradicted_or_unclear_claim_fails(tmp_path, label):
    value = labels({'S01': {'claims': [claim('S'), claim(label)], 'proposals': [YES],
                            'editorial': [editorial((5, 5, 5, 5), 'human_confirmed')]}})
    metrics, rows, _ = evaluate(tmp_path, ledger([case('S01', 'article', 'accepted')]), value)
    assert metrics['claims'][label] == 1 and metrics['ungrounded_rate'] == '1/2'
    assert metrics['affected_articles'] == '1/1' and rows[0]['usable'] == 'not_usable'


def test_proposal_and_editorial_anchor_rules(tmp_path):
    failing = {**YES, 'conditional': 'unclear'}
    value = labels({'S01': {'claims': [claim('S')], 'proposals': [YES, failing],
                            'editorial': [editorial((5, 5, 5, 5), 'human_confirmed')]},
                    'S02': {'claims': [claim('S')], 'proposals': [YES],
                            'editorial': [editorial((5, 2, 5, 5), 'human_confirmed')]}})
    metrics, rows, _ = evaluate(tmp_path, ledger(standard_cases()[:2]), value)
    assert metrics['proposal_failures'] == '1/3'
    assert [r['usable_basis'] for r in rows] == ['grounding or proposal failure', 'editorial below anchor 3']


def test_missing_proposal_records_never_pass(tmp_path):
    value = labels({'S01': {'claims': [claim('S')], 'editorial': [editorial((5, 5, 5, 5), 'human_confirmed')]}})
    metrics, rows, _ = evaluate(tmp_path, ledger([case('S01', 'article', 'accepted')]), value)
    assert (rows[0]['usable'], rows[0]['usable_basis']) == ('unaudited', 'no proposal judgments')
    assert metrics['proposal_failures'] == 'N/A' and metrics['proposals_not_recorded'] == 1


def test_summary_level_counts_with_unclear_claim_fail(tmp_path):
    value = labels({'S02': {'claim_summary': {'counts': {'S': 4, 'Q': 1}, 'provenance': 'ai_assisted'},
                            'proposal_summary': {'total': 4, 'failed': 0, 'provenance': 'ai_assisted'},
                            'editorial': [editorial((5, 4, 4, 4), 'human_confirmed')]}})
    metrics, rows, _ = evaluate(tmp_path, ledger([case('S02', 'article', 'accepted')]), value)
    assert metrics['ungrounded_rate'] == '1/5' and rows[0]['usable'] == 'not_usable'


def test_human_editorial_is_final_and_ai_scores_are_retained(tmp_path):
    value = labels({'S01': {'claims': [claim('S')] * 4, 'proposals': [YES] * 4,
                            'editorial': [editorial((5, 4, 4, 4), 'ai_assisted'),
                                          editorial((5, 4, 4, 5), 'human_confirmed')]}},
                   [{'cases': ['S01'], 'statement': 'No unsupported or unclear claims identified',
                     'provenance': 'human_aggregate_confirmation', 'source': 'x.md'}])
    metrics, rows, text = evaluate(tmp_path, ledger([case('S01', 'article', 'accepted')]), value)
    judgment = rows[0]['judgment']
    assert judgment['editorial']['mean'] == 4.5 and judgment['editorial']['provenance'] == 'human_confirmed'
    assert judgment['ai_editorial'] == [editorial((5, 4, 4, 4), 'ai')['scores']]
    assert judgment['claim_provenance'] == ['ai_assisted']  # never relabelled as human
    assert rows[0]['usable_basis'].startswith('AI-assisted item labels + candidate aggregate confirmation')
    assert metrics['editorial_median_of_means'] == 4.5
    assert 'item labels stay AI-assisted' in text and 'S01 5/4/4/4' in text


def test_latency_types_are_separate(tmp_path):
    metrics, _, _ = evaluate(tmp_path, ledger(standard_cases()))
    assert metrics['provider_inference_ms']['median'] == 6000 and metrics['provider_inference_ms']['n'] == 4
    assert metrics['end_to_end_case_ms']['median'] == 6030
    assert metrics['human_review_ms']['total'] == 80000
    assert metrics['supported_inference_ms']['median'] == 10000


def test_costs_use_recorded_prices_and_flag_unknown(tmp_path):
    usage = {'input_tokens': 2048, 'output_tokens': 403, 'cached_tokens': 0, 'cache_write_tokens': 1254}
    assert attempt_cost(usage, PRICES) == round((794 * 2 + 1254 * 2.5 + 403 * 10) / 1e6, 6) == 0.008753
    cases = standard_cases()
    cases[0]['attempts'][0]['estimated_cost_usd'] = None
    metrics, _, _ = evaluate(tmp_path, ledger(cases))
    assert metrics['attempts_with_unknown_cost'] == 1 and metrics['cost_recomputation_matches'] is False
    assert metrics['estimated_cost_usd_total'] == round(0.006 + 0.0025 + 0.0025, 6)
    assert metrics['estimated_cost_per_usable'] == 'N/A'


def test_changed_input_is_refused(tmp_path):
    evaluate(tmp_path, ledger(standard_cases()))
    (tmp_path / 'ledger.json').write_text('{}', encoding='utf-8')
    with pytest.raises(EvaluationError, match='changed'):
        run(tmp_path / 'selection.json', tmp_path / 'private' / 'again', tmp_path)


def test_real_profile_report_requires_a_private_directory(tmp_path):
    with pytest.raises(EvaluationError, match='private directory'):
        evaluate(tmp_path, ledger(standard_cases()), dataset='real_profile_private', out='public')


def test_report_is_byte_reproducible(tmp_path):
    _, _, first = evaluate(tmp_path, ledger(standard_cases()))
    second = (run(tmp_path / 'selection.json', tmp_path / 'private' / 'second', tmp_path)['synthetic']
              .read_text(encoding='utf-8'))
    assert first == second and 'estimated inference costs' in first and 'not account charges' in first


def test_usability_needs_structure_first():
    assert usability(False, {'audited': True}) == ('not_usable', 'structure')


def test_evaluator_cannot_reach_a_provider():
    code = ('import sys, evaluation.offline_report; '
            'print(sorted(m for m in sys.modules if m.split(".")[0] in '
            '("openai", "httpx", "httpcore", "requests", "urllib3", "app") ))')
    result = subprocess.run([sys.executable, '-B', '-c', code], capture_output=True, text=True, timeout=120, cwd=ROOT)
    assert result.returncode == 0 and result.stdout.strip() == "['app', 'app.article']"
    source = Path(report.__file__).read_text(encoding='utf-8')
    for word in ('openai', 'api_key', 'OPENAI', 'httpx', 'socket', 'urllib'):
        assert word not in source

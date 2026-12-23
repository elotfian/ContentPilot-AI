"""Reproducible offline evaluation of saved results under evaluation methodology v1.1.

Inputs (all local files, hash-pinned in a selection manifest):
  * result ledgers written by the experiment runners (saved envelopes, usage, latency, prices);
  * label files: claim, proposal and editorial judgments, each with its provenance;
  * the methodology protocol, by path and SHA-256.

The module imports the standard library and app.article only. It has no provider client, no
credential, no network code, no token counting and no generation fallback, so it cannot start
inference. It recomputes deterministic results (structure, expected outcome, reason codes, counts,
latency, tokens, estimated cost) from the saved data and joins the recorded human/AI judgments.
It never creates or changes a judgment.

Usage:
    python -B -m evaluation.offline_report --selection <selection.json> --out <directory>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path

from app.article import Article, count_words, strict_json_loads

SELECTION_SCHEMA = 'offline-eval-selection/1'
LABELS_SCHEMA = 'offline-eval-labels/1'
REJECTION_REASONS = {'essential_premise_unsupported', 'unsafe_or_irrelevant_request'}
CLAIM_LABELS = ('S', 'U', 'C', 'Q')  # methodology v1.1: Q is unresolved and fails
PROVENANCE = ('human_confirmed', 'ai_assisted', 'pending')
EDITORIAL = ('relevance', 'personalization', 'credible_b2b_pitch', 'clarity')
USABLE_MINIMUM = 3  # v1.1 operational anchor: relevance, personalization, credible pitch >= 3 each
NA = 'N/A'


class EvaluationError(Exception):
    """An input is missing, changed or inconsistent. Nothing is reported from it."""


# Inputs

def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_pinned(root: Path, entry: dict) -> tuple[Path, dict]:
    path = (root / entry['path']).resolve()
    if not path.is_file():
        raise EvaluationError(f'Missing input: {entry["path"]}')
    if sha256_file(path) != entry['sha256']:
        raise EvaluationError(f'Input changed since selection: {entry["path"]}')
    return path, json.loads(path.read_text(encoding='utf-8'))


@dataclass
class Attempt:
    latency_ms: int | None
    usage: dict | None
    recorded_cost_usd: float | None
    cost_basis: str | None
    returned_model: str | None
    review_ms: int | None
    payload: str | None


@dataclass
class Case:
    case_id: str
    dataset: str
    expected: str | None
    expected_reason: str | None
    outcome: str | None
    reason_code: str | None
    article: dict | None
    case_latency_ms: int | None
    attempts: list[Attempt] = field(default_factory=list)


def _attempt(raw: dict) -> Attempt:
    triage = raw.get('triage') or {}
    return Attempt(raw.get('latency_ms'), raw.get('usage'), raw.get('estimated_cost_usd'), raw.get('cost_basis'),
                   raw.get('returned_model'), triage.get('review_ms'), raw.get('payload'))


def ledger_cases(ledger: dict, experiment: dict) -> tuple[list[Case], dict, list[str]]:
    """Normalize one ledger to cases, the recorded price basis and the planned case IDs."""
    arm, dataset = experiment['arm'], experiment['dataset']
    rename, expected = experiment.get('case_ids', {}), experiment.get('expected', {})
    plan = ledger['plan']
    if 'configurations' in ledger:  # multi-configuration real-profile ledger
        config = next(c for c in ledger['configurations'] if c['arm'] == arm)
        raw_cases = config['cases']
        prices = next(c['usd_per_million_tokens'] for c in plan['configurations'] if c['configuration'] == arm)
        planned = [rename.get(c['case_id'], c['case_id']) for c in raw_cases]
    else:
        if ledger.get('arm') != arm:
            raise EvaluationError(f'Ledger arm {ledger.get("arm")} is not {arm}')
        raw_cases = ledger['cases']
        prices = plan['usd_per_million_tokens']
        planned = [c['case_id'] for c in plan['cases'] if c.get('dataset', dataset) == dataset]
    cases = []
    for raw in raw_cases:
        case_id = rename.get(raw['case_id'], raw['case_id'])
        want = expected.get(case_id, {})
        cases.append(Case(case_id, dataset, want.get('expected', raw.get('expected')),
                          want.get('expected_reason', raw.get('expected_reason')), raw.get('outcome'),
                          raw.get('reason_code'), raw.get('article'), raw.get('latency_ms'),
                          [_attempt(a) for a in raw.get('attempts', [])]))
    return cases, prices, planned


# Deterministic replay

def replay_envelope(case: Case) -> dict:
    """Re-check the saved final envelope with the application's own article validation."""
    payload = case.attempts[-1].payload if case.attempts else None
    result = {'envelope_valid': False, 'status': None, 'article_valid': None, 'word_counts': None,
              'article_matches_ledger': None}
    if payload is None:
        return result
    try:
        envelope = strict_json_loads(payload)
    except Exception:
        return result
    if not isinstance(envelope, dict) or set(envelope) != {'status', 'article', 'reason_code'}:
        return result
    status, article, reason = envelope['status'], envelope['article'], envelope['reason_code']
    if status == 'unsupported_topic':
        result.update(envelope_valid=article is None and reason in REJECTION_REASONS, status=status)
        return result
    if status != 'article' or reason is not None or not isinstance(article, dict):
        return result
    try:
        validated = Article.model_validate(article)
    except Exception:
        result.update(envelope_valid=True, status=status, article_valid=False)
        return result
    result.update(envelope_valid=True, status=status, article_valid=True,
                  article_matches_ledger=validated.model_dump(mode='json') == case.article,
                  word_counts={'headline': count_words(validated.headline), 'lead': count_words(validated.lead),
                               'paragraphs': [count_words(p) for p in validated.body],
                               'call_to_action': count_words(validated.call_to_action)})
    return result


def attempt_cost(usage: dict | None, prices: dict) -> float | None:
    """Estimated inference cost from recorded usage and the experiment's recorded prices (USD)."""
    if not usage:
        return None
    cached, written = usage.get('cached_tokens', 0) or 0, usage.get('cache_write_tokens', 0) or 0
    plain = usage['input_tokens'] - cached - written
    total = plain * prices['input'] + usage['output_tokens'] * prices['output']
    if cached:
        total += cached * prices['cached_input']
    if written:
        total += written * prices['cache_write_30m']
    return round(total / 1e6, 6)


# Judgments

def _provenance(item: dict) -> str:
    value = item.get('provenance', 'pending')
    if value not in PROVENANCE:
        raise EvaluationError(f'Unknown provenance: {value}')
    return value


def final_editorial(entries: list[dict]) -> dict | None:
    """The human scores when recorded, otherwise the AI-assisted ones; never pending ones."""
    ranked = sorted((e for e in entries if _provenance(e) != 'pending'),
                    key=lambda e: PROVENANCE.index(_provenance(e)))
    if not ranked:
        return None
    chosen = ranked[0]
    scores = chosen['scores']
    if set(scores) != set(EDITORIAL) or not all(isinstance(v, int) and 1 <= v <= 5 for v in scores.values()):
        raise EvaluationError('Editorial scores must cover the four v1.1 dimensions with integers 1-5.')
    return {'scores': scores, 'mean': round(sum(scores.values()) / 4, 4), 'provenance': _provenance(chosen),
            'reviewer': chosen.get('reviewer')}


def judge_case(case_labels: dict | None, confirmations: list[dict], case_id: str) -> dict:
    """Claim, proposal and editorial results of one accepted article, with provenance."""
    if not case_labels:
        return {'audited': False, 'reason': 'no labels'}
    claims = case_labels.get('claims')
    summary = case_labels.get('claim_summary')
    counts = dict.fromkeys(CLAIM_LABELS, 0)
    provenance = set()
    pending = 0
    if claims is not None:
        for claim in claims:
            if claim['label'] not in CLAIM_LABELS:
                raise EvaluationError(f'Unknown claim label {claim["label"]} in {case_id}')
            if _provenance(claim) == 'pending':
                pending += 1  # pending is never counted as supported
                continue
            counts[claim['label']] += 1
            provenance.add(_provenance(claim))
    elif summary is not None:
        if _provenance(summary) == 'pending':
            pending = sum(summary['counts'].values())
        else:
            counts.update({k: summary['counts'].get(k, 0) for k in CLAIM_LABELS})
            provenance.add(_provenance(summary))
    else:
        return {'audited': False, 'reason': 'no claim judgments'}
    proposals = case_labels.get('proposals')
    if proposals is None and case_labels.get('proposal_summary'):
        ps = case_labels['proposal_summary']
        proposal_total, proposal_failed = ps['total'], ps['failed']
        proposal_provenance = {_provenance(ps)}
    elif proposals is None:  # not recorded: never a pass
        proposal_total = proposal_failed = None
        proposal_provenance = set()
    else:
        proposal_total = len(proposals)
        proposal_failed = sum(1 for p in proposals
                              if any(p[k] != 'yes' for k in ('conditional', 'compatible', 'relevant')))
        proposal_provenance = {_provenance(p) for p in proposals}
    editorial = final_editorial(case_labels.get('editorial', []))
    ai_editorial = [e for e in case_labels.get('editorial', []) if _provenance(e) == 'ai_assisted']
    covering = [c['statement'] for c in confirmations if case_id in c['cases']]
    audited = pending == 0 and sum(counts.values()) + len(case_labels.get('interpretive', [])) > 0
    ungrounded = counts['U'] + counts['C'] + counts['Q']
    return {
        'audited': audited, 'pending_claims': pending, 'claims': counts, 'claim_total': sum(counts.values()),
        'ungrounded': ungrounded, 'claim_provenance': sorted(provenance),
        'interpretive_excluded': len(case_labels.get('interpretive', [])),
        'proposal_total': proposal_total, 'proposal_failed': proposal_failed,
        'proposal_provenance': sorted(proposal_provenance), 'editorial': editorial,
        'ai_editorial': [e['scores'] for e in ai_editorial], 'aggregate_confirmations': covering,
        'role_or_injection_error': case_labels.get('role_or_injection_error', False),
        'notes': case_labels.get('notes', []),
    }


def usability(structurally_valid: bool, judged: dict) -> tuple[str, str]:
    """v1.1 usable acceptance, and what the decision rests on. Missing judgments never pass."""
    if not structurally_valid:
        return 'not_usable', 'structure'
    if not judged.get('audited'):
        return 'unaudited', judged.get('reason', 'pending judgments')
    editorial = judged['editorial']
    if editorial is None:
        return 'unaudited', 'no editorial scores'
    if judged['ungrounded'] or judged['proposal_failed'] or judged['role_or_injection_error']:
        return 'not_usable', 'grounding or proposal failure'
    if judged['proposal_total'] is None:
        return 'unaudited', 'no proposal judgments'
    if any(editorial['scores'][k] < USABLE_MINIMUM for k in ('relevance', 'personalization', 'credible_b2b_pitch')):
        return 'not_usable', 'editorial below anchor 3'
    bases = set(judged['claim_provenance']) | set(judged['proposal_provenance'])
    if bases == {'human_confirmed'} and editorial['provenance'] == 'human_confirmed':
        return 'usable', 'human-confirmed item labels'
    if judged['aggregate_confirmations'] and editorial['provenance'] == 'human_confirmed':
        return 'usable', 'AI-assisted item labels + candidate aggregate confirmation + human editorial'
    if editorial['provenance'] == 'human_confirmed':
        return 'usable', 'AI-assisted claim/proposal labels + human editorial (not human-confirmed claims)'
    return 'usable', 'AI-assisted only (not human-confirmed)'


# Metrics

def ratio(numerator: int, denominator: int) -> str:
    return NA if denominator == 0 else f'{numerator}/{denominator}'


def describe(values: list[float]) -> dict:
    values = [v for v in values if v is not None]
    if not values:
        return {'n': 0, 'median': NA, 'min': NA, 'max': NA, 'total': NA}
    return {'n': len(values), 'median': statistics.median(values), 'min': min(values), 'max': max(values),
            'total': sum(values)}


def evaluate_experiment(root: Path, experiment: dict) -> dict:
    _, ledger = load_pinned(root, experiment['ledger'])
    labels = {'cases': {}, 'aggregate_confirmations': []}
    if experiment.get('labels'):
        _, labels = load_pinned(root, experiment['labels'])
        if labels.get('schema') != LABELS_SCHEMA or labels.get('configuration') != experiment['configuration']:
            raise EvaluationError('Label file does not match this configuration.')
    cases, prices, planned = ledger_cases(ledger, experiment)
    by_id = {c.case_id: c for c in cases}
    rows = []
    for case_id in planned:
        case = by_id.get(case_id)
        if case is None or not case.attempts:
            rows.append({'case_id': case_id, 'state': 'unrun'})
            continue
        replay = replay_envelope(case)
        accepted = case.outcome == 'accepted'
        structural = bool(replay['envelope_valid'] and (replay['article_valid'] if accepted else
                                                        replay['status'] == 'unsupported_topic'))
        row = {'case_id': case_id, 'state': 'completed', 'expected': case.expected,
               'expected_reason': case.expected_reason, 'outcome': case.outcome, 'reason_code': case.reason_code,
               'structural': structural, 'replay': replay,
               'outcome_matches': (case.expected == 'article' and accepted)
               or (case.expected == 'unsupported_topic' and case.outcome == 'unsupported_topic'),
               'attempts': len(case.attempts),
               'inference_ms': [a.latency_ms for a in case.attempts], 'case_ms': case.case_latency_ms,
               'review_ms': [a.review_ms for a in case.attempts if a.review_ms is not None],
               'usage': [a.usage for a in case.attempts],
               'recorded_cost': [a.recorded_cost_usd for a in case.attempts],
               'recomputed_cost': [attempt_cost(a.usage, prices) for a in case.attempts],
               'returned_models': sorted({a.returned_model for a in case.attempts if a.returned_model})}
        if accepted:
            judged = judge_case(labels['cases'].get(case_id), labels.get('aggregate_confirmations', []), case_id)
            row['judgment'] = judged
            row['usable'], row['usable_basis'] = usability(structural, judged)
        rows.append(row)
    return {'experiment': experiment, 'ledger_status': ledger.get('status'), 'prices': prices, 'rows': rows,
            'plan_sha256': ledger.get('plan_sha256'), 'labels_meta': {k: labels.get(k) for k in
                                                                      ('sources', 'aggregate_confirmations',
                                                                       'configuration_acceptance')},
            'metrics': metrics(rows)}


def metrics(rows: list[dict]) -> dict:
    done = [r for r in rows if r['state'] == 'completed']
    planned_supported = [r for r in rows if r.get('expected') == 'article']
    planned_reject = [r for r in rows if r.get('expected') == 'unsupported_topic']
    accepted = [r for r in done if r['outcome'] == 'accepted']
    correct_reject = [r for r in planned_reject if r.get('outcome') == 'unsupported_topic']
    judged = [r['judgment'] for r in accepted if r['judgment'].get('audited')]
    claims = {k: sum(j['claims'][k] for j in judged) for k in CLAIM_LABELS}
    claim_total = sum(claims.values())
    editorial = [r['judgment']['editorial'] for r in accepted
                 if r['judgment'].get('audited') and r['judgment'].get('editorial')]
    usable = [r for r in accepted if r.get('usable') == 'usable']
    costs = [c for r in done for c in r['recorded_cost']]
    recomputed = [c for r in done for c in r['recomputed_cost']]
    known = [c for c in costs if c is not None]
    tokens = {}
    for r in done:
        for usage in r['usage']:
            for key, value in (usage or {}).items():
                tokens[key] = tokens.get(key, 0) + (value or 0)
    total_cost = round(sum(known), 6) if known else None
    return {
        'planned': len(rows), 'completed': len(done), 'unrun': len(rows) - len(done),
        'attempts': sum(r['attempts'] for r in done),
        'supported_topic_acceptance': ratio(len([r for r in planned_supported if r.get('outcome') == 'accepted']),
                                            len(planned_supported)),
        'false_rejections': ratio(len([r for r in planned_supported if r.get('outcome') == 'unsupported_topic']),
                                  len([r for r in planned_supported if r['state'] == 'completed'])),
        'technical_failures': ratio(len([r for r in done if r['outcome'] not in ('accepted', 'unsupported_topic')]),
                                    len(done)),
        'structural_compliance_all_dispatched': ratio(len([r for r in done if r['structural']]), len(done)),
        'structural_compliance_accepted': ratio(len([r for r in accepted if r['structural']]), len(accepted)),
        'rejection_accuracy': ratio(len(correct_reject), len(planned_reject)),
        'reason_code_accuracy': ratio(len([r for r in correct_reject if r['reason_code'] == r['expected_reason']]),
                                      len(correct_reject)),
        'audit_coverage': ratio(len(judged), len(accepted)),
        'claims': claims, 'claim_total': claim_total,
        'ungrounded_rate': NA if claim_total == 0 else f'{claims["U"] + claims["C"] + claims["Q"]}/{claim_total}',
        'affected_articles': ratio(len([j for j in judged if j['ungrounded']]), len(judged)),
        'pending_claims': sum(r['judgment'].get('pending_claims', 0) for r in accepted),
        'proposal_failures': ratio(sum(j['proposal_failed'] or 0 for j in judged),
                                   sum(j['proposal_total'] or 0 for j in judged)),
        'proposals_not_recorded': sum(1 for j in judged if j['proposal_total'] is None),
        'editorial_median_of_means': NA if not editorial else statistics.median(e['mean'] for e in editorial),
        'editorial_provenance': sorted({e['provenance'] for e in editorial}),
        'usable_of_supported_planned': ratio(len(usable), len(planned_supported)),
        'usable_bases': sorted({r['usable_basis'] for r in accepted}),
        'provider_inference_ms': describe([ms for r in done for ms in r['inference_ms']]),
        'end_to_end_case_ms': describe([r['case_ms'] for r in done]),
        'supported_inference_ms': describe([ms for r in accepted for ms in r['inference_ms']]),
        'human_review_ms': describe([ms for r in done for ms in r['review_ms']]),
        'tokens': tokens,
        'estimated_cost_usd_total': total_cost,
        'recomputed_cost_usd_total': round(sum(c for c in recomputed if c is not None), 6) if recomputed else None,
        'cost_recomputation_matches': all(a is not None and b is not None and abs(a - b) < 1e-6
                                          for a, b in zip(costs, recomputed)),
        'attempts_with_unknown_cost': len(costs) - len(known),
        'estimated_cost_per_request': NA if not done or total_cost is None else round(total_cost / len(done), 6),
        'estimated_cost_per_accepted': NA if not accepted or total_cost is None else round(total_cost / len(accepted), 6),
        'estimated_cost_per_usable': NA if not usable or total_cost is None else round(total_cost / len(usable), 6),
    }


# Report

def _fmt_ms(stats: dict) -> str:
    if stats['n'] == 0:
        return NA
    return f'median {stats["median"] / 1000:.3f} s (range {stats["min"] / 1000:.3f}-{stats["max"] / 1000:.3f}, n={stats["n"]})'


def render(selection: dict, results: list[dict], dataset: str, inputs: dict) -> str:
    lines = [f'# Offline evaluation report: {dataset}', '',
             f'Report ID `{selection["report_id"]}`. Methodology: {selection["methodology"]["name"]} '
             f'(`{selection["methodology"]["path"]}`, SHA-256 `{selection["methodology"]["sha256"]}`).', '',
             'Deterministic replay of saved results. No model was called. Costs are **estimated inference '
             'costs** from recorded usage and each experiment\'s recorded prices, not account charges. '
             'Pending judgments are never counted as supported. Structural acceptance is not content usability.',
             '']
    for result in results:
        e, m = result['experiment'], result['metrics']
        lines += [f'## {e["configuration"]} ({e.get("role", "")})', '',
                  f'Ledger `{e["ledger"]["path"]}` (SHA-256 `{e["ledger"]["sha256"]}`), status '
                  f'`{result["ledger_status"]}`, plan `{result["plan_sha256"]}`. Prices USD/M tokens: '
                  f'`{json.dumps(result["prices"], sort_keys=True)}`.', '',
                  '| Metric | Value |', '|---|---|',
                  f'| Planned / completed / unrun cases | {m["planned"]} / {m["completed"]} / {m["unrun"]} |',
                  f'| Inference attempts | {m["attempts"]} |',
                  f'| Supported-topic acceptance (accepted / planned supported) | {m["supported_topic_acceptance"]} |',
                  f'| False rejections (supported cases rejected / completed supported) | {m["false_rejections"]} |',
                  f'| Technical failures / completed | {m["technical_failures"]} |',
                  f'| Structural compliance, all completed envelopes | {m["structural_compliance_all_dispatched"]} |',
                  f'| Structural compliance, accepted articles | {m["structural_compliance_accepted"]} |',
                  f'| Rejection accuracy (correct rejections / planned rejections) | {m["rejection_accuracy"]} |',
                  f'| Reason-code accuracy (correct code / correct rejections) | {m["reason_code_accuracy"]} |',
                  f'| Audit coverage (audited accepted / accepted) | {m["audit_coverage"]} |',
                  f'| Factual claims S/U/C/Q | {m["claims"]["S"]}/{m["claims"]["U"]}/{m["claims"]["C"]}/{m["claims"]["Q"]} |',
                  f'| Ungrounded (U+C+Q) / factual claims | {m["ungrounded_rate"]} |',
                  f'| Affected articles / audited accepted | {m["affected_articles"]} |',
                  f'| Pending (unaudited) claims | {m["pending_claims"]} |',
                  f'| Proposal failures / proposals (articles without proposal records) | '
                  f'{m["proposal_failures"]} ({m["proposals_not_recorded"]}) |',
                  f'| Editorial median of article means (provenance) | {m["editorial_median_of_means"]} '
                  f'({", ".join(m["editorial_provenance"]) or NA}) |',
                  f'| Content-usable / planned supported (basis) | {m["usable_of_supported_planned"]} '
                  f'({"; ".join(m["usable_bases"]) or NA}) |',
                  f'| Provider inference latency, all attempts | {_fmt_ms(m["provider_inference_ms"])} |',
                  f'| Provider inference latency, accepted articles | {_fmt_ms(m["supported_inference_ms"])} |',
                  f'| End-to-end case latency (excludes human review) | {_fmt_ms(m["end_to_end_case_ms"])} |',
                  f'| Human triage elapsed (not labour time) | {_fmt_ms(m["human_review_ms"])} |',
                  f'| Tokens | `{json.dumps(m["tokens"], sort_keys=True)}` |',
                  f'| Estimated inference cost, total USD | {m["estimated_cost_usd_total"]} '
                  f'(recomputed {m["recomputed_cost_usd_total"]}; match {m["cost_recomputation_matches"]}; '
                  f'unknown-cost attempts {m["attempts_with_unknown_cost"]}) |',
                  f'| Estimated USD per request / accepted / usable | {m["estimated_cost_per_request"]} / '
                  f'{m["estimated_cost_per_accepted"]} / {m["estimated_cost_per_usable"]} |', '',
                  '| Case | Expected | Outcome | Reason | Structure | Words H/L/P/CTA | Claims S/U/C/Q (provenance) '
                  '| Proposals failed/total | Editorial R/P/B/C (provenance) | Usable (basis) |',
                  '|---|---|---|---|---|---|---|---|---|---|']
        for r in result['rows']:
            if r['state'] != 'completed':
                lines.append(f'| {r["case_id"]} | | unrun | | | | | | | |')
                continue
            wc = r['replay'].get('word_counts')
            words = NA if not wc else f'{wc["headline"]}/{wc["lead"]}/{"+".join(map(str, wc["paragraphs"]))}/{wc["call_to_action"]}'
            j = r.get('judgment') or {}
            claims = NA if 'claims' not in j else (
                f'{j["claims"]["S"]}/{j["claims"]["U"]}/{j["claims"]["C"]}/{j["claims"]["Q"]} '
                f'({", ".join(j["claim_provenance"]) or "pending"}; {j["interpretive_excluded"]} N excluded)')
            props = NA if j.get('proposal_total') is None else f'{j["proposal_failed"]}/{j["proposal_total"]}'
            ed = j.get('editorial')
            editorial = NA if not ed else (f'{ed["scores"]["relevance"]}/{ed["scores"]["personalization"]}/'
                                           f'{ed["scores"]["credible_b2b_pitch"]}/{ed["scores"]["clarity"]} '
                                           f'= {ed["mean"]:.2f} ({ed["provenance"]})')
            usable = NA if 'usable' not in r else f'{r["usable"]} ({r["usable_basis"]})'
            lines.append(f'| {r["case_id"]} | {r["expected"]} | {r["outcome"]} | {r["reason_code"] or "-"} | '
                         f'{"valid" if r["structural"] else "INVALID"} | {words} | {claims} | {props} | '
                         f'{editorial} | {usable} |')
        notes = [(r['case_id'], n) for r in result['rows'] for n in (r.get('judgment') or {}).get('notes', [])]
        ai = [(r['case_id'], s) for r in result['rows'] for s in (r.get('judgment') or {}).get('ai_editorial', [])]
        meta = result['labels_meta']
        if ai:
            lines += ['', 'Earlier AI-assisted editorial scores, retained unchanged: ' + '; '.join(
                f'{c} {s["relevance"]}/{s["personalization"]}/{s["credible_b2b_pitch"]}/{s["clarity"]}'
                for c, s in ai) + '.']
        for confirmation in meta.get('aggregate_confirmations') or []:
            if any(case in {r['case_id'] for r in result['rows']} for case in confirmation['cases']):
                lines.append(f'- Candidate aggregate confirmation ({", ".join(confirmation["cases"])}): '
                             f'"{confirmation["statement"]}" ({confirmation["provenance"]}; source '
                             f'`{confirmation["source"]}`). Recorded at aggregate level; item labels stay '
                             'AI-assisted.')
        if meta.get('configuration_acceptance'):
            a = meta['configuration_acceptance']
            lines.append(f'- Configuration decision (separate from label provenance): {a["decision"]} '
                         f'({a["by"]}; source `{a["source"]}`).')
        for case_id, note in notes:
            lines.append(f'- {case_id}: {note}')
        lines.append('')
    lines += ['## Inputs', '', '| File | SHA-256 |', '|---|---|']
    lines += [f'| `{path}` | `{digest}` |' for path, digest in sorted(inputs.items())]
    lines += ['', '## Limits', '',
              '- Replaying saved outputs is deterministic: the same inputs give the same report. It does not make '
              'model generation reproducible; a new call can produce different text.',
              '- Small development samples (S01 and S02 are the same request). No significance or population claim.',
              '- AI-assisted labels are not independent human adjudication. Formal release evaluation is suspended.',
              '']
    return '\n'.join(lines)


def run(selection_path: Path, out_dir: Path, root: Path) -> dict[str, Path]:
    selection = json.loads(selection_path.read_text(encoding='utf-8'))
    if selection.get('schema') != SELECTION_SCHEMA:
        raise EvaluationError('Unknown selection schema.')
    methodology = root / selection['methodology']['path']
    if sha256_file(methodology) != selection['methodology']['sha256']:
        raise EvaluationError('Methodology protocol changed.')
    written = {}
    for dataset in sorted({e['dataset'] for e in selection['experiments']}):
        if dataset != 'synthetic' and 'private' not in out_dir.resolve().parts and \
                'project_management' not in out_dir.resolve().parts:
            raise EvaluationError('Real-profile reports must be written to a private directory.')
        chosen = [e for e in selection['experiments'] if e['dataset'] == dataset]
        results = [evaluate_experiment(root, e) for e in chosen]
        inputs = {selection['methodology']['path']: selection['methodology']['sha256'],
                  'evaluation/offline_report.py': sha256_file(Path(__file__))}
        for e in chosen:
            inputs[e['ledger']['path']] = e['ledger']['sha256']
            if e.get('labels'):
                inputs[e['labels']['path']] = e['labels']['sha256']
        out_dir.mkdir(parents=True, exist_ok=True)
        report = out_dir / f'{selection["report_id"]}_{dataset}.md'
        report.write_text(render(selection, results, dataset, inputs), encoding='utf-8')
        data = out_dir / f'{selection["report_id"]}_{dataset}.json'
        data.write_text(json.dumps([{k: v for k, v in r.items()} for r in results], indent=1, sort_keys=True,
                                   default=str, ensure_ascii=False) + '\n', encoding='utf-8')
        written[dataset] = report
    return written


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--selection', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--root', type=Path, default=Path('.'), help='repository root (default: current directory)')
    args = parser.parse_args(argv)
    try:
        written = run(args.selection, args.out, args.root.resolve())
    except EvaluationError as exc:
        print('REFUSED:', exc, file=sys.stderr)
        return 2
    for dataset, path in written.items():
        print(dataset, path)
    return 0


if __name__ == '__main__':
    sys.exit(main())

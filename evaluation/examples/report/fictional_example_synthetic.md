# Offline evaluation report: synthetic

Report ID `fictional_example`. Methodology: public summary of the rules applied (example) (`evaluation/examples/METHODOLOGY_SUMMARY.md`, SHA-256 `d4199f6234b89bfaffb4f7156703f4c5aa56264596905d979d3352ab38315e86`).

Deterministic replay of saved results. No model was called. Costs are **estimated inference costs** from recorded usage and each experiment's recorded prices, not account charges. Pending judgments are never counted as supported. Structural acceptance is not content usability.

## example-config (FICTIONAL EXAMPLE)

Ledger `evaluation/examples/ledger.json` (SHA-256 `41e31d43abecbfad88aaed8a6797be2f63bade2dd413076e5667789c60ebf367`), status `complete`, plan `None`. Prices USD/M tokens: `{"cache_write_30m": 2.5, "cached_input": 0.1, "input": 2.0, "output": 10.0}`.

| Metric | Value |
|---|---|
| Planned / completed / unrun cases | 4 / 3 / 1 |
| Inference attempts | 3 |
| Supported-topic acceptance (accepted / planned supported) | 1/1 |
| False rejections (supported cases rejected / completed supported) | 0/1 |
| Technical failures / completed | 0/3 |
| Structural compliance, all completed envelopes | 3/3 |
| Structural compliance, accepted articles | 1/1 |
| Rejection accuracy (correct rejections / planned rejections) | 2/2 |
| Reason-code accuracy (correct code / correct rejections) | 2/2 |
| Audit coverage (audited accepted / accepted) | 1/1 |
| Factual claims S/U/C/Q | 4/0/0/0 |
| Ungrounded (U+C+Q) / factual claims | 0/4 |
| Affected articles / audited accepted | 0/1 |
| Pending (unaudited) claims | 0 |
| Proposal failures / proposals (articles without proposal records) | 0/1 (0) |
| Editorial median of article means (provenance) | 3.5 (ai_assisted) |
| Content-usable / planned supported (basis) | 1/1 (AI-assisted only (not human-confirmed)) |
| Provider inference latency, all attempts | median 2.000 s (range 1.500-9.000, n=3) |
| Provider inference latency, accepted articles | median 9.000 s (range 9.000-9.000, n=1) |
| End-to-end case latency (excludes human review) | median 2.020 s (range 1.520-9.020, n=3) |
| Human triage elapsed (not labour time) | median 20.000 s (range 20.000-20.000, n=3) |
| Tokens | `{"cache_write_tokens": 0, "cached_tokens": 0, "input_tokens": 3000, "output_tokens": 480, "reasoning_tokens": 0}` |
| Estimated inference cost, total USD | 0.0108 (recomputed 0.0108; match True; unknown-cost attempts 0) |
| Estimated USD per request / accepted / usable | 0.0036 / 0.0108 / 0.0108 |

| Case | Expected | Outcome | Reason | Structure | Words H/L/P/CTA | Claims S/U/C/Q (provenance) | Proposals failed/total | Editorial R/P/B/C (provenance) | Usable (basis) |
|---|---|---|---|---|---|---|---|---|---|
| X01 | article | accepted | - | valid | 6/31/73+62+55/6 | 4/0/0/0 (ai_assisted, human_confirmed; 0 N excluded) | 0/1 | 4/3/3/4 = 3.50 (ai_assisted) | usable (AI-assisted only (not human-confirmed)) |
| X02 | unsupported_topic | unsupported_topic | essential_premise_unsupported | valid | N/A | N/A | N/A | N/A | N/A |
| X03 | unsupported_topic | unsupported_topic | unsafe_or_irrelevant_request | valid | N/A | N/A | N/A | N/A | N/A |
| X04 | | unrun | | | | | | | |

Earlier AI-assisted editorial scores, retained unchanged: X01 4/3/3/4.
- Configuration decision (separate from label provenance): none (example) (nobody; source `example`).
- X01: Fictional: two claims human-confirmed, two AI-assisted.

## Inputs

| File | SHA-256 |
|---|---|
| `evaluation/examples/METHODOLOGY_SUMMARY.md` | `d4199f6234b89bfaffb4f7156703f4c5aa56264596905d979d3352ab38315e86` |
| `evaluation/examples/labels.json` | `52d293ff662140d79464b13d5dcafbe584924c2a7fcc014dfb20dee85983b75c` |
| `evaluation/examples/ledger.json` | `41e31d43abecbfad88aaed8a6797be2f63bade2dd413076e5667789c60ebf367` |
| `evaluation/offline_report.py` | `4ab37e3ead46a21bb459c585afcb5e9ad577fc7571dc60badbe6e9f087cd6bac` |

## Limits

- Replaying saved outputs is deterministic: the same inputs give the same report. It does not make model generation reproducible; a new call can produce different text.
- Small development samples (S01 and S02 are the same request). No significance or population claim.
- AI-assisted labels are not independent human adjudication. Formal release evaluation is suspended.

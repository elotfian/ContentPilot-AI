# Rules applied by `evaluation/offline_report.py` (public summary)

This summary describes how the offline evaluator scores saved results. The authoritative methodology (v1.1) is a private project record; this file only lists the rules the tool implements.

- **Structure.** Every saved envelope is parsed again with duplicate-key rejection and validated with `app/article.py`: four fields; headline 1–10 words; lead 30–50; body exactly three paragraphs, 180–250 words in total; call to action 1–15. A rejection must have `article: null` and a known `reason_code`.
- **Outcomes.** Supported-topic acceptance = accepted / planned supported cases. Rejection accuracy = correct rejections / planned rejections. Reason-code accuracy = correct codes / correct rejections. Unrun cases stay in the planned denominators.
- **Claims.** Each factual claim is labelled S (supported), U (unsupported), C (contradicted) or Q (unclear, which fails). Ungrounded rate = (U+C+Q) / all factual claims of fully audited accepted articles. Interpretive non-factual phrases (N) are excluded from the denominator. No claims: N/A.
- **Provenance.** Each judgment is `human_confirmed`, `ai_assisted` or `pending`. Pending judgments are never counted as supported. An article with any pending claim is not audited. Aggregate confirmations are reported separately and never relabel item judgments.
- **Usable article.** Structurally valid; all claims S; no failed proposal (conditional, compatible, relevant); relevance, personalization and credible B2B pitch each at least 3; no role or injection error. A missing judgment never passes.
- **Editorial.** Four scores from 1 to 5 with equal weight; median of article means. Human scores take precedence over AI-assisted ones, which are kept and shown.
- **Latency.** Provider inference time, end-to-end case time (without human review) and human triage time are reported separately, as median and range.
- **Cost.** Estimated inference cost from recorded usage and the prices recorded with each experiment, never today's prices. Not an invoice.

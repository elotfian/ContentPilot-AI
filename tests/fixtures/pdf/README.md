# Synthetic PDF adapter fixtures

All PDFs are generated from fictional content. No real company profiles, secrets or private documents are included.

- `plain.pdf`, `multi.pdf`: readable text, with one and two pages.
- `blank.pdf`, `image_only.pdf`, `mixed_blank.pdf`, `short.pdf`: quality failure cases. The mixed document has a readable first page and a blank second page. The image contains rasterized text but no text layer.
- `password.pdf`: opening password `fixture-password`; `encrypted_open.pdf`: empty opening password, still encrypted. Both use a synthetic owner password `fixture-owner`.
- `pages_19.pdf`, `pages_20.pdf`, `pages_21.pdf`: exact page-count boundaries.
- `chars_49999.pdf`, `chars_50000.pdf`, `chars_50001.pdf`: expected cumulative extracted Unicode character counts, including inserted newlines. The repeated text is intentionally synthetic and designed only to exercise the character boundary.

The committed PDFs are sufficient to run the tests; no extra dependencies are needed. Optional `generate_fixtures.py` is the generator (ReportLab 4.4.9 and Pillow 12.3.0 in the preparation environment). Regeneration is not part of pytest; it may change PDF hashes, which tests compute from the actual fixture. Character counts were first checked with pdfplumber 0.11.9; the test suite checks them again with the installed version.

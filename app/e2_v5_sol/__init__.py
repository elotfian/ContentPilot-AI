"""E2-v5-Sol: the E2-v4-Sol request with a revised generation prompt. Experimental.

One Sol generation per article, checked by the existing article validation. No
verifier, repair, retry, retrieval or fallback.

This is a separate package on purpose. The approved plans of E2-v4, E2-v4-Sol,
E2-v4-Terra and the real-profile comparison hash every module directly inside app/,
app/adapters/ and ui/. Adding or editing a file there would make them refuse to run.
"""

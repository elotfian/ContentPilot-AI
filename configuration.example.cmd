@echo off
rem Configuration example for the ContentPilot AI (Windows CMD). NO SECRETS: this file must never contain a key.
rem Copy the lines you need into the terminal, or run "call configuration.example.cmd" after editing a private copy.

rem ---- Backend (FastAPI) ----
rem Synthetic demo: APP_MODE must be test.
rem   set APP_MODE=test
rem Final configuration (E2-v5-Sol): leave APP_MODE unset (dev) and select the policy.
rem   set GENERATION_POLICY=e2-v5-sol
rem External processing: only "false" is accepted. Any other value stops startup.
set EXTERNAL_PROCESSING_ALLOWED=false
rem Optional: logical scope label and context lifetime in seconds (at most 86400).
rem   set APP_SCOPE=local-demo
rem   set CONTEXT_TTL_SECONDS=86400

rem ---- UI (Streamlit) ----
rem   set API_BASE_URL=http://127.0.0.1:8000
rem Label: synthetic for the synthetic demo, experimental for the final configuration.
rem   set UI_ARTIFACT_MODE=synthetic
rem Optional timeouts in seconds (the article timeout must exceed the backend deadline in experimental mode).
rem   set UI_CONTEXT_TIMEOUT_SECONDS=60
rem   set UI_ARTICLE_TIMEOUT_SECONDS=135

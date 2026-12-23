# Two images from one file: --target api and --target ui.
# Built and tested locally on 2026-12-18 (Docker Desktop, Linux engine); not deployed. See "Containers" in README.md.
# Pin the base image by digest once an approved build has run.
FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin appuser
WORKDIR /srv
COPY pyproject.toml constraints-windows-py312.txt ./
COPY app ./app

FROM base AS api
# pyproject.toml names both packages, but only app is present in this image.
RUN python -m pip install -c constraints-windows-py312.txt . \
    && install -d -o appuser private/runtime
USER appuser
ENV PORT=8000 EXTERNAL_PROCESSING_ALLOWED=false
EXPOSE 8000
# Default: the final POC configuration, selected explicitly for this command only (not as an image
# ENV, which would leak into other commands such as the synthetic demo in compose.yaml). External
# processing stays disabled, so POST /articles answers 503 until a reviewed change and an
# authorized client exist. exec makes the server process 1, so it receives the stop signal.
CMD ["sh", "-c", "GENERATION_POLICY=e2-v5-sol exec python -m uvicorn app.e2_v5_sol.service:create_e2_v5_sol_app --factory --host 0.0.0.0 --port \"$PORT\""]

FROM base AS ui
COPY ui ./ui
RUN python -m pip install -c constraints-windows-py312.txt ".[ui]"
USER appuser
# Streamlit writes small state files to the home directory.
ENV PORT=8501 HOME=/tmp
EXPOSE 8501
CMD ["sh", "-c", "exec python -m streamlit run ui/streamlit_app.py --server.address=0.0.0.0 --server.port=\"$PORT\""]

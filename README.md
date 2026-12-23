# ContentPilot AI

An AI-powered B2B content generation prototype designed to transform company profiles and marketing objectives into structured, personalized newsletter articles.

## Overview

ContentPilot AI combines document processing, evidence-grounded LLM generation, deterministic output validation, and PDF export in a modular application.

The project explores how generative AI can support marketing workflows while addressing factual reliability, personalization, operational cost, and maintainability.

## Features

- Sender and receiver company profile ingestion from text-based PDFs
- Context-aware article generation pipeline
- Role-separated source evidence
- Structured JSON output and deterministic validation
- Streamlit interface with article preview
- PDF export without regenerating the article
- Context persistence and expiration
- Automated unit and integration tests
- Containerized local demonstration

## Architecture

```mermaid
flowchart TD
    A[Streamlit UI] --> B[FastAPI Backend]
    B --> C[PDF Extraction and Validation]
    C --> D[(SQLite Context Store)]
    B --> D
    B --> E[Evidence and Prompt Construction]
    E --> F[Model Adapter]
    F --> G[Structured Output Validation]
    G --> A
    A --> H[PDF Export]
```

The frontend communicates with the backend through HTTP. Document processing, generation policies, storage, and model integration are separated into independent components.

## Technology Stack

| Component | Technology |
|---|---|
| Backend | FastAPI, Uvicorn |
| Frontend | Streamlit |
| Validation | Pydantic |
| AI integration | LLM SDK adapter |
| Document processing | pdfplumber |
| Storage | SQLite |
| HTTP client | httpx |
| PDF export | ReportLab |
| Testing | pytest |
| Containers | Docker, Docker Compose |

## API

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/contexts` | Upload sender and receiver profiles and create a context |
| POST | `/articles` | Generate an article using a context and marketing topic |

The article structure includes a headline, lead, three body paragraphs, and a call to action.

Articles are not persisted by the backend.

## AI Engineering Approach

The generation pipeline uses role-separated source evidence, grounded instructions, structured model output, and deterministic validation.

Documented facts are distinguished from proposed applications and potential benefits. Unsupported essential topics can be rejected rather than silently producing an article.

The codebase also includes alternative generation and verification strategies for experimentation.

Structural validation does not guarantee factual accuracy. Human editorial review remains necessary.

## Project Structure

```text
ContentPilot-AI/
├── app/
│   ├── adapters/
│   ├── e2_v5_sol/
│   ├── sol_v/
│   └── ...
├── ui/
├── tests/
│   ├── fixtures/
│   ├── integration/
│   └── unit/
├── evaluation/
├── Dockerfile
├── compose.yaml
├── pyproject.toml
└── README.md
```

## Installation

Python 3.12 is recommended.

Create and activate a virtual environment on Windows:

```cmd
python -m venv .venv
call .venv\Scripts\activate.bat
```

Install the application and test dependencies:

```cmd
python -m pip install -c constraints-windows-py312.txt ".[test]"
```

## Run the Local Demonstration

The repository includes a deterministic synthetic demonstration.
No API key or external inference is required.

### Terminal 1 — Backend

```cmd
set APP_MODE=test
set GENERATION_POLICY=
set EXTERNAL_PROCESSING_ALLOWED=false
python -m uvicorn app.synthetic_demo:create_synthetic_app --factory --host 127.0.0.1 --port 8000
```

### Terminal 2 — Frontend

```cmd
set API_BASE_URL=http://127.0.0.1:8000
set UI_ARTIFACT_MODE=synthetic
python -m streamlit run ui/streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

Open http://127.0.0.1:8501.

Use the included fictional profiles:

- Sender: `tests/fixtures/synthetic/sender.pdf`
- Receiver: `tests/fixtures/synthetic/receiver.pdf`
- Topic: `Inventory planning`

Create a context, generate an article, review the preview, and export the PDF.

The synthetic demonstration accepts the designated evidence and topic. It is not a general-purpose live LLM service.

## Testing

Latest local regression run: **1,216 passed, 1 skipped, 0 failed** (Python 3.12.13).

Run the offline test suite:

```cmd
python -m pytest -q
```

Test coverage includes document ingestion, API behavior, generation policies, output validation, storage, provider error handling, UI integration, and PDF rendering.

The evaluation directory includes offline evaluation utilities and fictional examples.

## Containers

Start the local synthetic demonstration using Docker Compose:

```cmd
docker compose up --build
```

The frontend is available at http://127.0.0.1:8501.

Stop the services:

```cmd
docker compose down
```

## Proposed Cloud Architecture

![Proposed Google Cloud Architecture](docs/cloud-architecture.svg)

A future Google Cloud deployment could use:

- Separate Cloud Run services for the frontend and backend
- Firestore for persistent contexts
- IAM and service-to-service authentication
- Secret Manager for credentials
- Cloud Logging and Monitoring
- Artifact Registry for container images

This architecture is proposed, not deployed.

## Current Status and Limitations

This repository contains a local proof of concept.

- External model inference is disabled in this publication version.
- The synthetic demonstration uses fictional inputs and scripted output.
- Scanned PDFs requiring OCR are not supported.
- Human review is required before distributing generated articles.
- Production authentication, cloud deployment, and broader empirical evaluation remain future work.

No confidential company profiles, API credentials, runtime databases, or private evaluation records are included.

## Author

Elaheh Lotfian

### Future Improvements

- Integrate independent semantic verification and bounded repair.
- Expand evaluation and comparative benchmarking.
- Optimize inference cost and latency through model selection and prompt caching.
- Enable controlled live LLM inference.
- Strengthen authentication, data isolation, and monitoring.
- Deploy on Google Cloud with automated CI/CD pipelines.
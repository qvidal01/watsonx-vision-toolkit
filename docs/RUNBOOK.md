---
runbook: true
repo: watsonx-vision-toolkit
status: paused
type: tool
updated: 2026-12-01
health: unknown
deploy: GitHub Pages documentation via .github/workflows/docs.yml
next: resolve existing type issues and remove the non-blocking mypy allowance from CI
owner: aiqso
verdict: keep
---

# watsonx-vision-toolkit — Runbook

## Purpose

Reusable Python toolkit for vision-based document analysis with IBM Watsonx AI or Ollama.
It covers classification, extraction, authenticity and fraud checks, cross-document
validation, and decision engines. The README says it came from the IBM Watsonx Loan Preprocessing Agents project.

## Stack

- Python 3.10+ package, version `0.2.1` in `pyproject.toml`, built with Hatchling.
- Optional IBM Watsonx dependencies: `langchain-ibm` and `ibm-watson-machine-learning`.
- Optional Ollama dependency: `langchain-ollama`; CLI dependency: Click.
- CLI entry point: `watsonx-vision`.
- Tests and checks: pytest, pytest-cov, pytest-asyncio, Ruff, mypy, and Black.
- Documentation: MkDocs Material, mkdocstrings, and pymdown extensions.
- GitHub Actions tests Python 3.10–3.13 and runs Ruff; mypy uses `|| true`, so it does not fail CI.

## Where it runs

The library runs wherever its Python package and selected provider dependencies are
installed. Docs show Ollama at `http://localhost:11434` and IBM Watsonx at a user-configured
URL and project ID. MkDocs is configured for `https://qvidal01.github.io/watsonx-vision-toolkit/`
with GitHub Pages deployment; current provider and documentation availability is unknown.

## Run / deploy

```bash
# Install from source with providers and development tools
git clone https://github.com/qvidal01/watsonx-vision-toolkit.git
cd watsonx-vision-toolkit
python3 -m pip install -e ".[all,dev]"
```

```bash
# Or install the published package with all optional features
python3 -m pip install "watsonx-vision-toolkit[all]"
```

```bash
# Configure and check a local Ollama setup
export VISION_PROVIDER=ollama
export OLLAMA_URL=http://localhost:11434
export VISION_MODEL_ID=llava:latest
watsonx-vision config --validate
watsonx-vision classify document.png
```

```bash
# Run repository checks
pytest tests/ -v --cov=watsonx_vision --cov-report=term-missing
ruff check watsonx_vision/ tests/
ruff format --check watsonx_vision/ tests/
mypy watsonx_vision/ --ignore-missing-imports --no-error-summary
```

```bash
# Build documentation locally
python3 -m pip install "watsonx-vision-toolkit[docs]"
mkdocs build --strict
```

Documentation deployment is configured to run on `main` pushes that change docs or
MkDocs configuration, and on manual dispatch. Actual deployment status is unknown.

## Health & recovery

Health is unknown; this runbook records repository configuration rather than live
service or CI state. For a clean local recovery, reinstall the development environment,
then run the same checks used by CI and validate provider configuration before analyzing
a document:

```bash
python3 -m pip install -e ".[all,dev]"
pytest tests/ -v --cov=watsonx_vision --cov-report=term-missing
ruff check watsonx_vision/ tests/
ruff format --check watsonx_vision/ tests/
mypy watsonx_vision/ --ignore-missing-imports --no-error-summary
watsonx-vision config --validate
```

Provider import failures are documented as requiring the matching `ollama` or
`watsonx` extra. A missing CLI requires the `cli` extra.

## Current status

Paused by the required recency rule: the newest commit is 2026-10-28, 34 days before
this update. The latest commits removed an internal LAN IP from `CLAUDE.md`, restricted
Claude workflow triggers to owners and collaborators, and captured local WIP. The most
recent product changes in July fixed Ollama `max_tokens` handling, exported
`LLMProvider`, and corrected provider import gating. `pyproject.toml` reports version
0.2.1 while the changelog's latest entry is 0.2.0. The clearest documented follow-up is
to resolve existing type issues so mypy can become a blocking CI gate.

Verdict reason: keep the distinct reusable toolkit; it received recent maintenance and has documented package, CLI, CI, and documentation workflows despite its paused cadence.

## Links

- Repository: `https://github.com/qvidal01/watsonx-vision-toolkit`
- Documentation (configured): `https://qvidal01.github.io/watsonx-vision-toolkit/`
- PyPI project (declared): `https://pypi.org/project/watsonx-vision-toolkit/`
- Issues: `https://github.com/qvidal01/watsonx-vision-toolkit/issues`
- Source project named by the README: IBM Watsonx Loan Preprocessing Agents
- Odoo project: not named in `CLAUDE.md` or `docs/`

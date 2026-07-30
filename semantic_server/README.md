# GNM Semantic Sampler Server

A small FastAPI server wrapping GNM's `semantic_sampler` module (identity
and expression sampling from semantic labels: gender/ethnicity, named
expressions). This runs in a **separate, plain Python environment** —
never under Houdini's hython — because `semantic_sampler.py` hard-imports
TensorFlow, which is not bundled with Houdini and is too heavy/fragile to
add to Houdini's embedded Python.

## Setup

Requires Python 3.13.

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt   # Windows
# .venv/bin/python -m pip install -r requirements.txt          # Linux/macOS
```

Set `PYTHONPATH` to your GNM clone (the directory containing `gnm/`, e.g.
`D:\dev\GNM`) so `from gnm.shape import semantic_sampler` resolves.

## Run

The port is configurable via the `GNM_SEMANTIC_PORT` environment variable
(default `8000`) — the same `${VAR:-default}` convention used by the
sibling `kimodo-houdini-bridge` project (`KIMODO_PORT`), so a future
Dockerfile/compose file can reuse it unchanged:

```
# bash / Docker CMD:
uvicorn server:app --host 0.0.0.0 --port ${GNM_SEMANTIC_PORT:-8000}

# PowerShell:
uvicorn server:app --host 0.0.0.0 --port $env:GNM_SEMANTIC_PORT   # set the env var first, or omit --port for the uvicorn default
```

## Test

```
pytest tests -v
```

## API

- `GET /health` — `{"status": "ok"}` once both decoder models are loaded.
- `POST /sample_identity` — body `{"gender": 0|1, "ethnicity": 0-3, "seed": int}` → `{"identity": [253 floats]}`.
- `POST /sample_expression` — body `{"label": 0-19, "seed": int}` → `{"expression": [383 floats]}`.

Docker deployment is not set up yet — this is a local-dev-only server for now.

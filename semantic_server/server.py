"""FastAPI server wrapping GNM's TensorFlow-based semantic_sampler.

Run with a plain Python 3.11+ venv (see requirements.txt) — never with
hython. Requires GNM on PYTHONPATH (e.g. PYTHONPATH=D:\\dev\\GNM) so
`from gnm.shape import semantic_sampler` resolves.

  uvicorn server:app --host 0.0.0.0 --port 8000
"""

from fastapi import FastAPI

app = FastAPI(title="GNM Semantic Sampler Server")


@app.get("/health")
def health():
    return {"status": "ok"}

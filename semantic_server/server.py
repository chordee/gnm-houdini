"""FastAPI server wrapping GNM's TensorFlow-based semantic_sampler.

Managed with uv (Python 3.13; see README.md, `uv sync`) — never with
hython. Requires GNM on PYTHONPATH (e.g. PYTHONPATH=D:\\dev\\GNM) so
`from gnm.shape import semantic_sampler` resolves.

  uv run uvicorn server:app --host 0.0.0.0 --port 8000
"""

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from gnm.shape import semantic_sampler

app = FastAPI(title="GNM Semantic Sampler Server")

_identity_sampler = semantic_sampler.IdentitySampler()
_expression_sampler = semantic_sampler.ExpressionSampler()


class SampleIdentityRequest(BaseModel):
    gender: int
    ethnicity: int
    seed: int


class SampleExpressionRequest(BaseModel):
    label: int
    seed: int


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/sample_identity")
def sample_identity(req: SampleIdentityRequest):
    try:
        gender = semantic_sampler.Gender(req.gender)
        ethnicity = semantic_sampler.Ethnicity(req.ethnicity)
        rng = np.random.default_rng(req.seed)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    vectors = _identity_sampler.sample_identity(gender, ethnicity, rng=rng)
    return {"identity": vectors[0].tolist()}


@app.post("/sample_expression")
def sample_expression(req: SampleExpressionRequest):
    try:
        label = semantic_sampler.Expression(req.label)
        rng = np.random.default_rng(req.seed)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    vectors = _expression_sampler.sample_expression(label, rng=rng)
    return {"expression": vectors[0].tolist()}

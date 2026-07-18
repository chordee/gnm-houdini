"""Core logic for the GNM Head HDA. Callable headlessly via hython."""

from __future__ import annotations

import numpy as np
from gnm.shape import gnm_numpy

_MODEL = None


def get_model():
    global _MODEL
    if _MODEL is None:
        _MODEL = gnm_numpy.GNM.from_local(
            version=gnm_numpy.GNMMajorVersion.V3,
            variant=gnm_numpy.GNMVariant.HEAD,
        )
    return _MODEL


def group_slices(names):
    slices = {}
    start = 0
    prev = None
    for i, name in enumerate(names):
        prefix = str(name).rsplit("_", 1)[0]
        if prefix != prev:
            if prev is not None:
                slices[prev] = slice(start, i)
            prev = prefix
            start = i
    if prev is not None:
        slices[prev] = slice(start, len(names))
    return slices


def identity_from_seed(model, seed, strength):
    rng = np.random.default_rng(seed)
    return rng.normal(size=model.identity_dim) * strength


def generate(model, identity):
    expression = np.zeros(model.expression_dim)
    rotations = np.zeros((model.num_joints, 3))
    translation = np.zeros(3)
    return model(identity, expression, rotations, translation)


def build_geometry(geo, seed, strength):
    model = get_model()
    identity = identity_from_seed(model, seed, strength)
    verts = np.asarray(generate(model, identity), dtype=float)
    tris = np.asarray(model.triangles, dtype=int)
    geo.createPoints(verts.tolist())
    geo.createPolygons(tris.tolist())

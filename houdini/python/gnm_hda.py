"""Core logic for the GNM Head HDA. Callable headlessly via hython."""

import json

import hou
import numpy as np

try:
    from gnm.shape import gnm_numpy
except ImportError as exc:
    raise ImportError(
        "Cannot import GNM. Check that the GNM_REPO and GNM_HOUDINI environment"
        " variables point at your GNM clone and this repository, and that the"
        " pure-Python deps are installed into deps/ (see README, Installation)."
    ) from exc

_MODEL = None

IDENTITY_MULTIPARM_GROUPS = {"head": "head", "teeth": "teeth"}
EXPRESSION_MULTIPARM_GROUPS = {
    "left_eye_region": "lefteye",
    "right_eye_region": "righteye",
    "lower_face_region": "lowerface",
    "tongue": "tongue",
}
JOINT_PARMS = {
    "neck": "neck_rot",
    "head": "head_rot",
    "left_eye": "lefteye_rot",
    "right_eye": "righteye_rot",
}

# GNM winds triangles counter-clockwise; Houdini's front faces are clockwise.
# Polygons and UVs must share this order or UVs land on the wrong corners.
CORNER_ORDER = [0, 2, 1]


def get_model():
    global _MODEL
    if _MODEL is None:
        try:
            _MODEL = gnm_numpy.GNM.from_remote(
                version=gnm_numpy.GNMMajorVersion.V3,
                variant=gnm_numpy.GNMVariant.HEAD,
            )
        except Exception as exc:
            raise RuntimeError(
                "Failed to load the GNM Head model data. GNM downloads it on first"
                " use, so check network access and that the GNM clone at GNM_REPO"
                " is up to date (see README, Installation)."
            ) from exc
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


def _rng(seed):
    # default_rng rejects negatives; wrapping leaves non-negative seeds unchanged.
    return np.random.default_rng(seed % 2**64)


def identity_from_seed(model, seed, strength):
    rng = _rng(seed)
    return rng.normal(size=model.identity_dim) * strength


def expression_from_seed(model, seed, strength):
    rng = _rng(seed)
    return rng.normal(size=model.expression_dim) * strength


def apply_offsets(base, slices, offsets):
    out = np.array(base, dtype=float)
    for group, entries in offsets.items():
        sl = slices.get(group)
        if sl is None:
            continue
        size = sl.stop - sl.start
        for index, value in entries.items():
            if 0 <= index < size:
                out[sl.start + index] += value
    return out


def parse_semantic_vector(json_str, dim):
    if not json_str:
        return np.zeros(dim)
    try:
        values = json.loads(json_str)
    except json.JSONDecodeError as exc:
        raise ValueError(f"semantic vector parm is not valid JSON: {exc}") from exc
    if not isinstance(values, list):
        raise ValueError(
            f"semantic vector parm must decode to a JSON array, got {type(values).__name__}"
        )
    if len(values) != dim:
        raise ValueError(
            f"semantic vector has {len(values)} values, expected {dim}"
        )
    return np.asarray(values, dtype=float)


def compose_identity(model, seed, strength, offsets, semantic_vector=None, semantic_strength=0.0):
    base = identity_from_seed(model, seed, strength)
    if semantic_vector is not None:
        base = base + semantic_strength * semantic_vector
    return apply_offsets(base, group_slices(model.identity_names), offsets)


def compose_expression(model, seed, strength, offsets, semantic_vector=None, semantic_strength=0.0):
    base = expression_from_seed(model, seed, strength)
    if semantic_vector is not None:
        base = base + semantic_strength * semantic_vector
    return apply_offsets(base, group_slices(model.expression_names), offsets)


def generate(model, identity, expression=None, rotations=None, translation=None):
    return model(identity, expression, rotations, translation)


def add_uv_attribute(geo, model):
    tris = np.asarray(model.triangles, dtype=int)
    tri_uvs = np.asarray(model.triangle_uvs, dtype=float)
    expected_shape = (tris.shape[0], 3, 2)
    if tri_uvs.shape != expected_shape:
        raise ValueError(
            f"model.triangle_uvs has shape {tri_uvs.shape}, expected"
            f" {expected_shape} to correspond 1:1 with model.triangles"
        )
    geo.addAttrib(hou.attribType.Vertex, "uv", (0.0, 0.0, 0.0))
    flat = np.zeros((tri_uvs.shape[0] * tri_uvs.shape[1], 3), dtype=float)
    flat[:, :2] = tri_uvs[:, CORNER_ORDER].reshape(-1, 2)
    geo.setVertexFloatAttribValues("uv", flat.ravel().tolist())


def _multiparm_offsets(node, slices, parm_groups):
    offsets = {}
    for prefix, base in parm_groups.items():
        size = slices[prefix].stop - slices[prefix].start
        count = min(int(node.evalParm(base + "_components")), size)
        entries = {}
        for i in range(count):
            if node.evalParm(f"{base}_enable{i}"):
                value = float(node.evalParm(f"{base}_val{i}"))
                if value:
                    entries[i] = value
        if entries:
            offsets[prefix] = entries
    return offsets


def read_params(model, node):
    identity_slices = group_slices(model.identity_names)
    identity_offsets = _multiparm_offsets(
        node, identity_slices, IDENTITY_MULTIPARM_GROUPS)
    eyes_size = identity_slices["eyes"].stop - identity_slices["eyes"].start
    eyes = {i: float(node.evalParm(f"eyes_val{i}")) for i in range(eyes_size)
            if node.evalParm(f"eyes_val{i}")}
    if eyes:
        identity_offsets["eyes"] = eyes

    expression_slices = group_slices(model.expression_names)
    expression_offsets = _multiparm_offsets(
        node, expression_slices, EXPRESSION_MULTIPARM_GROUPS)
    pupils_slice = expression_slices.get("pupils")
    pupils_size = 0 if pupils_slice is None else pupils_slice.stop - pupils_slice.start
    if pupils_size != 1:
        raise RuntimeError(
            f"Expected exactly 1 pupils component, found {pupils_size}."
            " Rebuild the HDA (scripts/build_hda.py) against this model version."
        )
    iris = float(node.evalParm("iris_val"))
    if iris:
        expression_offsets["pupils"] = {0: iris}

    missing_joints = [name for name in model.joint_names if name not in JOINT_PARMS]
    if missing_joints:
        raise RuntimeError(
            f"No pose parameter defined for joints: {missing_joints}. Rebuild"
            " the HDA (scripts/build_hda.py) against this model version."
        )
    rotations = np.deg2rad([node.evalParmTuple(JOINT_PARMS[name])
                            for name in model.joint_names])
    translation = np.asarray(node.evalParmTuple("translation"), dtype=float)

    semantic_identity = parse_semantic_vector(
        node.evalParm("semantic_identity_json"), model.identity_dim)
    semantic_expression = parse_semantic_vector(
        node.evalParm("semantic_expression_json"), model.expression_dim)

    return {
        "seed": int(node.evalParm("seed")),
        "strength": float(node.evalParm("strength")),
        "exp_seed": int(node.evalParm("exp_seed")),
        "exp_strength": float(node.evalParm("exp_strength")),
        "identity_offsets": identity_offsets,
        "expression_offsets": expression_offsets,
        "rotations": rotations,
        "translation": translation,
        "semantic_identity": semantic_identity,
        "semantic_strength": float(node.evalParm("semantic_strength")),
        "semantic_expression": semantic_expression,
        "semantic_expression_strength": float(node.evalParm("semantic_expression_strength")),
    }


def build_geometry(geo, node):
    model = get_model()
    params = read_params(model, node)
    identity = compose_identity(
        model, params["seed"], params["strength"], params["identity_offsets"],
        semantic_vector=params["semantic_identity"],
        semantic_strength=params["semantic_strength"])
    expression = compose_expression(
        model, params["exp_seed"], params["exp_strength"], params["expression_offsets"],
        semantic_vector=params["semantic_expression"],
        semantic_strength=params["semantic_expression_strength"])
    verts = np.asarray(
        generate(model, identity, expression,
                 params["rotations"], params["translation"]),
        dtype=float)
    tris = np.asarray(model.triangles, dtype=int)[:, CORNER_ORDER]
    geo.createPoints(verts.tolist())
    geo.createPolygons(tris.tolist())
    add_uv_attribute(geo, model)

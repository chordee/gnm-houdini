"""Core logic for the GNM Head HDA. Callable headlessly via hython."""

import functools

import hou
import numpy as np

try:
    from gnm.shape import gnm_numpy
    from gnm.shape import semantic_sampler
except ImportError as exc:
    raise ImportError(
        "Cannot import GNM. Check that the GNM_REPO and GNM_HOUDINI environment"
        " variables point at your GNM clone and this repository, that the clone"
        " is at commit 029b771 or later, and that the pure-Python deps are installed"
        " into deps/ (see README, Installation)."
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

# Named expressions of GNM's OPENXR_HEAD model, in the order the HDA shows them.
# Each name is also the parm name, prefixed with "shape_".
FACE_SHAPES = {
    "Brows": (
        "inner_brow_raiser_l", "inner_brow_raiser_r",
        "outer_brow_raiser_l", "outer_brow_raiser_r",
        "brow_lowerer_l", "brow_lowerer_r",
    ),
    "Eyes": (
        "eyes_closed_l", "eyes_closed_r",
        "upper_lid_raiser_l", "upper_lid_raiser_r",
        "lid_tightener_l", "lid_tightener_r",
        "eyes_look_up_l", "eyes_look_up_r",
        "eyes_look_down_l", "eyes_look_down_r",
        "eyes_look_left_l", "eyes_look_left_r",
        "eyes_look_right_l", "eyes_look_right_r",
    ),
    "Cheeks and Nose": (
        "cheek_puff_l", "cheek_puff_r",
        "cheek_raiser_l", "cheek_raiser_r",
        "cheek_suck_l", "cheek_suck_r",
        "nose_wrinkler_l", "nose_wrinkler_r",
    ),
    "Jaw": (
        "jaw_drop", "jaw_thrust", "jaw_sideways_left", "jaw_sideways_right",
        "chin_raiser_t", "chin_raiser_b",
    ),
    "Mouth": (
        "lip_corner_puller_l", "lip_corner_puller_r",
        "lip_corner_depressor_l", "lip_corner_depressor_r",
        "lip_stretcher_l", "lip_stretcher_r",
        "dimpler_l", "dimpler_r",
        "upper_lip_raiser_l", "upper_lip_raiser_r",
        "lower_lip_depressor_l", "lower_lip_depressor_r",
        "lip_pucker_l", "lip_pucker_r",
        "lip_pressor_l", "lip_pressor_r",
        "lip_tightener_l", "lip_tightener_r",
        "lip_funneler_lt", "lip_funneler_rt", "lip_funneler_lb", "lip_funneler_rb",
        "lip_suck_lt", "lip_suck_rt", "lip_suck_lb", "lip_suck_rb",
        "lips_toward", "mouth_left", "mouth_right",
    ),
    "Tongue": (
        "tongue_out", "tongue_up", "tongue_down", "tongue_left", "tongue_right",
    ),
}

# GNM winds quads counter-clockwise; Houdini's front faces are clockwise.
# Polygons and UVs must share this order or UVs land on the wrong corners.
CORNER_ORDER = [0, 3, 2, 1]


def _load_model(variant):
    try:
        return gnm_numpy.GNM.from_remote(
            version=gnm_numpy.GNMMajorVersion.V4, variant=variant)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load the GNM {variant} model data. GNM downloads it on first"
            " use, so check network access and that the GNM clone at GNM_REPO"
            " is up to date (see README, Installation)."
        ) from exc


def get_model():
    global _MODEL
    if _MODEL is None:
        _MODEL = _load_model(gnm_numpy.GNMVariant.HEAD)
    return _MODEL


@functools.cache
def face_shape_basis():
    model = _load_model(gnm_numpy.GNMVariant.OPENXR_HEAD)
    return dict(zip(model.expression_names, np.asarray(model.expression_basis)))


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


@functools.cache
def _sampler(sampler_class):
    # GNM bundles semantic decoders for v3 only. They fit v4, whose identity
    # and expression bases are the same as v3's.
    return sampler_class.from_local(gnm_numpy.GNMMajorVersion.V3)


def semantic_identity(gender, ethnicity, seed):
    sampler = _sampler(semantic_sampler.IdentitySampler)
    return sampler.sample_identity(gender, ethnicity, rng=_rng(seed))[0]


def semantic_expression(label, seed):
    sampler = _sampler(semantic_sampler.ExpressionSampler)
    return sampler.sample_expression(label, rng=_rng(seed))[0]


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


def generate(model, identity, expression=None, rotations=None, translation=None,
             face_shapes=None):
    # GNM's bases are float32. Float64 inputs make numpy convert them every call.
    identity, expression, rotations, translation = (
        np.asarray(np.zeros(shape) if p is None else p, dtype=np.float32)
        for p, shape in (
            (identity, model.identity_dim),
            (expression, model.expression_dim),
            (rotations, (model.num_joints, 3)),
            (translation, 3),
        ))
    if not face_shapes:
        return model(identity, expression, rotations, translation)
    # The same steps as GNM.__call__, with the shapes added before skinning so
    # that they follow the pose.
    verts = (model.vertex_positions_bind_pose(identity, expression)
             + model.compute_pose_correctives(rotations))
    basis = face_shape_basis()
    for name, weight in face_shapes.items():
        verts = verts + np.float32(weight) * basis[name]
    return model.vertex_positions_world(
        verts, model.joint_positions_bind_pose(identity), rotations, translation)


def add_uv_attribute(geo, model):
    quad_uvs = np.asarray(model.quad_uvs_udim, dtype=float)
    expected_shape = (len(model.quads), 4, 2)
    if quad_uvs.shape != expected_shape:
        raise ValueError(
            f"model.quad_uvs_udim has shape {quad_uvs.shape}, expected"
            f" {expected_shape} to correspond 1:1 with model.quads"
        )
    geo.addAttrib(hou.attribType.Vertex, "uv", (0.0, 0.0, 0.0))
    flat = np.zeros((quad_uvs.shape[0] * quad_uvs.shape[1], 3), dtype=float)
    flat[:, :2] = quad_uvs[:, CORNER_ORDER].reshape(-1, 2)
    geo.setVertexFloatAttribValues("uv", flat.ravel().tolist())


@functools.cache
def _template_geometry():
    model = get_model()
    geo = hou.Geometry()
    quads = np.asarray(model.quads, dtype=int)[:, CORNER_ORDER]
    geo.createPoints(np.asarray(model.template_vertex_positions).tolist())
    geo.createPolygons(quads.tolist())
    add_uv_attribute(geo, model)
    return geo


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

    identity_vector = None
    semantic_strength = float(node.evalParm("semantic_strength"))
    if semantic_strength:
        identity_vector = semantic_identity(
            node.evalParm("semantic_gender"), node.evalParm("semantic_ethnicity"),
            int(node.evalParm("semantic_seed")))
    expression_vector = None
    semantic_expression_strength = float(node.evalParm("semantic_expression_strength"))
    if semantic_expression_strength:
        expression_vector = semantic_expression(
            node.evalParm("semantic_expression_label"),
            int(node.evalParm("semantic_expression_seed")))

    face_shapes = {}
    for names in FACE_SHAPES.values():
        for name in names:
            weight = float(node.evalParm("shape_" + name))
            if weight:
                face_shapes[name] = weight

    return {
        "seed": int(node.evalParm("seed")),
        "strength": float(node.evalParm("strength")),
        "exp_seed": int(node.evalParm("exp_seed")),
        "exp_strength": float(node.evalParm("exp_strength")),
        "identity_offsets": identity_offsets,
        "expression_offsets": expression_offsets,
        "rotations": rotations,
        "translation": translation,
        "semantic_identity": identity_vector,
        "semantic_strength": semantic_strength,
        "semantic_expression": expression_vector,
        "semantic_expression_strength": semantic_expression_strength,
        "face_shapes": face_shapes,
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
    verts = np.ascontiguousarray(
        generate(model, identity, expression,
                 params["rotations"], params["translation"], params["face_shapes"]),
        dtype=np.float32)
    geo.copy(_template_geometry())
    geo.setPointFloatAttribValuesFromString("P", verts)

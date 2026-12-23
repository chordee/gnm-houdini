"""Core logic for the GNM Head HDA. Callable headlessly via hython."""

import functools
import json
import os

import hou
import numpy as np

try:
    from gnm.shape import gnm_common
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

FACE_SHAPE_NAMES = [name for names in FACE_SHAPES.values() for name in names]

# Detail attributes that let a GNM Body follow this head. The weights of
# FACE_SHAPES_ATTRIB are in the order of FACE_SHAPE_NAMES. ROTATIONS_ATTRIB holds
# an axis-angle rotation in radians, about the world axes, per joint of JOINT_PARMS.
EXPRESSION_ATTRIB = "gnm_expression"
FACE_SHAPES_ATTRIB = "gnm_face_shapes"
IDENTITY_ATTRIB = "gnm_identity"
ROTATIONS_ATTRIB = "gnm_rotations"

# GNM winds quads counter-clockwise; Houdini's front faces are clockwise.
# Polygons and UVs must share this order or UVs land on the wrong corners.
CORNER_ORDER = [0, 3, 2, 1]


def load_model(variant):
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
        _MODEL = load_model(gnm_numpy.GNMVariant.HEAD)
    return _MODEL


@functools.cache
def face_shape_basis():
    model = load_model(gnm_numpy.GNMVariant.OPENXR_HEAD)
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


def _file_key(path):
    stat = os.stat(path)
    return path, stat.st_mtime_ns, stat.st_size


def load_gnm_file(path):
    return _load_gnm_file(*_file_key(path))


@functools.lru_cache(maxsize=8)
def _load_gnm_file(path, mtime_ns, size):
    model = get_model()
    shapes = {
        "identity": (model.identity_dim,),
        "expression": (model.expression_dim,),
        "rotations": (model.num_joints, 3),
        "translation": (3,),
    }
    with np.load(path, allow_pickle=False) as npz:
        arrays = {name: npz[name] for name in npz.files}
    unknown = sorted(arrays.keys() - shapes.keys() - {"version"})
    if unknown:
        raise ValueError(
            f"{path}: unknown arrays {unknown}. A GNM file may hold"
            f" {', '.join(shapes)}, and version.")
    if "version" in arrays:
        version = str(arrays.pop("version"))
        if version.split(".")[0] not in ("3", "4"):
            raise ValueError(f"{path}: version {version!r} is not GNM Head v3 or v4.")
    data = {}
    for name, array in arrays.items():
        shape = shapes[name]
        if array.shape == shape:
            array = array[None]
        if array.shape[1:] != shape or len(array) == 0:
            dims = ", ".join(map(str, shape))
            raise ValueError(
                f"{path}: {name} has shape {array.shape}, expected ({dims})"
                f" or (frames, {dims}).")
        array = array.astype(np.float32)
        if not np.isfinite(array).all():
            raise ValueError(f"{path}: {name} has values that are not finite.")
        data[name] = array
    counts = {len(array) for array in data.values()} - {1}
    if len(counts) > 1:
        raise ValueError(
            f"{path}: the arrays have different frame counts {sorted(counts)}."
            " Each array needs the same count, or a single frame.")
    return data


def gnm_file_frame(data, frame, start, smooth=0):
    """Returns the file's values at frame, averaged with `smooth` frames on
    each side. The range shrinks evenly near the ends of the clip, so a steady
    motion is not pulled inward there. Identity is never averaged."""
    if not data:
        return {}
    count = max(len(array) for array in data.values())
    row = int(np.clip(np.floor(frame - start + 0.5), 0, count - 1))
    values = {}
    for name, array in data.items():
        i = min(row, len(array) - 1)
        radius = 0 if name == "identity" else min(smooth, i, len(array) - 1 - i)
        if radius > 0:
            values[name] = _weighted_average(
                array[i - radius:i + radius + 1], rotations=name == "rotations")
        else:
            values[name] = array[i]
    return values


def _weighted_average(window, rotations):
    # The weights fall off linearly from the middle frame.
    radius = len(window) // 2
    weights = radius + 1.0 - np.abs(np.arange(-radius, radius + 1))
    weights /= weights.sum()
    if not rotations:
        return np.tensordot(weights, window, axes=1)
    # Axis-angle values jump at 180 degrees, so average rotation matrices and
    # take the nearest rotation.
    matrices = gnm_common.axis_angle_to_rotation_matrix(window.astype(float))
    u, _, vt = np.linalg.svd(np.tensordot(weights, matrices, axes=1))
    u[..., -1] *= np.linalg.det(u @ vt)[..., None]
    return np.asarray(gnm_common.rotation_matrix_to_axis_angles(u @ vt))


def _is_number(value, limit):
    # NaN fails the comparison, and so does a value the array type cannot hold.
    # JSON true and false load as bool, which Python counts as an int.
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and abs(value) <= limit)


def load_openxr_file(path):
    return _load_openxr_file(*_file_key(path))


@functools.lru_cache(maxsize=8)
def _load_openxr_file(path, mtime_ns, size):
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    frames = doc.get("frames") if isinstance(doc, dict) else None
    if not isinstance(frames, list) or not frames:
        raise ValueError(f"{path}: expected an object with a non-empty frames list.")
    fps = doc.get("fps")
    columns = {name: i for i, name in enumerate(FACE_SHAPE_NAMES)}
    times = np.empty(len(frames))
    weights = np.zeros((len(frames), len(FACE_SHAPE_NAMES)), dtype=np.float32)
    for i, frame in enumerate(frames):
        if not isinstance(frame, dict):
            raise ValueError(f"{path}: frame {i} is not an object.")
        if "time" in frame:
            if not _is_number(frame["time"], float(np.finfo(np.float64).max)):
                raise ValueError(f"{path}: frame {i} has a time that is not a finite number.")
            times[i] = frame["time"]
        elif _is_number(fps, float(np.finfo(np.float64).max)) and fps > 0:
            times[i] = i / fps
        else:
            raise ValueError(
                f"{path}: frame {i} has no time, so fps must be a positive number.")
        frame_weights = frame.get("weights", {})
        if not isinstance(frame_weights, dict):
            raise ValueError(f"{path}: frame {i} has weights that are not an object.")
        for name, value in frame_weights.items():
            if name not in columns:
                raise ValueError(f"{path}: frame {i} has an unknown weight {name!r}.")
            if not _is_number(value, float(np.finfo(np.float32).max)):
                raise ValueError(
                    f"{path}: frame {i} has a {name} weight that is not a finite number.")
            weights[i, columns[name]] = value
    if np.any(np.diff(times) <= 0):
        raise ValueError(f"{path}: frame times must increase.")
    return times - times[0], weights


def openxr_file_frame(data, frame, start, fps):
    times, weights = data
    return weights[int(np.argmin(np.abs(times - (frame - start) / fps)))]


def compose_rotations(first, then):
    # Axis-angle rotations: turn by `first`, then by `then`, per joint.
    matrices = (gnm_common.axis_angle_to_rotation_matrix(np.asarray(then, dtype=float))
                @ gnm_common.axis_angle_to_rotation_matrix(np.asarray(first, dtype=float)))
    return np.asarray(gnm_common.rotation_matrix_to_axis_angles(matrices))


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


def template_geometry(model):
    geo = hou.Geometry()
    quads = np.asarray(model.quads, dtype=int)[:, CORNER_ORDER]
    geo.createPoints(np.asarray(model.template_vertex_positions).tolist())
    geo.createPolygons(quads.tolist())
    add_uv_attribute(geo, model)
    return geo


@functools.cache
def _template_geometry():
    return template_geometry(get_model())


def _multiparm_offsets(node, slices, parm_groups, warnings):
    offsets = {}
    for prefix, base in parm_groups.items():
        size = slices[prefix].stop - slices[prefix].start
        requested = int(node.evalParm(base + "_components"))
        if requested > size:
            warnings.append(f"{base}_components is {requested}, but the model has only"
                            f" {size}. Entries {size} and up do nothing.")
        count = min(requested, size)
        entries = {}
        for i in range(count):
            if node.evalParm(f"{base}_enable{i}"):
                value = float(node.evalParm(f"{base}_val{i}"))
                if value:
                    entries[i] = value
        if entries:
            offsets[prefix] = entries
    return offsets


def read_identity_offsets(node, slices, parm_groups, warnings):
    offsets = _multiparm_offsets(node, slices, parm_groups, warnings)
    eyes_size = slices["eyes"].stop - slices["eyes"].start
    eyes = {i: float(node.evalParm(f"eyes_val{i}")) for i in range(eyes_size)
            if node.evalParm(f"eyes_val{i}")}
    if eyes:
        offsets["eyes"] = eyes
    return offsets


def read_expression(model, node, warnings):
    """Returns the Expression tab as keyword arguments for compose_expression."""
    expression_slices = group_slices(model.expression_names)
    expression_offsets = _multiparm_offsets(
        node, expression_slices, EXPRESSION_MULTIPARM_GROUPS, warnings)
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

    semantic_vector = None
    semantic_strength = float(node.evalParm("semantic_expression_strength"))
    if semantic_strength:
        semantic_vector = semantic_expression(
            node.evalParm("semantic_expression_label"),
            int(node.evalParm("semantic_expression_seed")))
    return {
        "seed": int(node.evalParm("exp_seed")),
        "strength": float(node.evalParm("exp_strength")),
        "offsets": expression_offsets,
        "semantic_vector": semantic_vector,
        "semantic_strength": semantic_strength,
    }


def read_params(model, node):
    warnings = []
    identity_offsets = read_identity_offsets(
        node, group_slices(model.identity_names), IDENTITY_MULTIPARM_GROUPS, warnings)
    expression = read_expression(model, node, warnings)

    missing_joints = [name for name in model.joint_names if name not in JOINT_PARMS]
    if missing_joints:
        raise RuntimeError(
            f"No pose parameter defined for joints: {missing_joints}. Rebuild"
            " the HDA (scripts/build_hda.py) against this model version."
        )
    rotations = np.deg2rad([node.evalParmTuple(JOINT_PARMS[name])
                            for name in model.joint_names])
    translation = np.asarray(node.evalParmTuple("translation"), dtype=float)

    from_file = {}
    gnm_path = node.evalParm("gnm_file")
    if gnm_path:
        from_file = gnm_file_frame(
            load_gnm_file(gnm_path), hou.frame(), node.evalParm("gnm_file_start"),
            node.evalParm("gnm_file_smooth"))
    if "expression" in from_file:
        from_file["expression"] = (
            node.evalParm("gnm_file_exp_strength") * from_file["expression"])
    if "rotations" in from_file:
        rotations = compose_rotations(from_file["rotations"], rotations)
    if "translation" in from_file:
        translation = translation + from_file["translation"]

    identity_vector = None
    semantic_strength = float(node.evalParm("semantic_strength"))
    if semantic_strength:
        identity_vector = semantic_identity(
            node.evalParm("semantic_gender"), node.evalParm("semantic_ethnicity"),
            int(node.evalParm("semantic_seed")))

    face_shapes = {}
    for names in FACE_SHAPES.values():
        for name in names:
            weight = float(node.evalParm("shape_" + name))
            if weight:
                face_shapes[name] = weight
    openxr_path = node.evalParm("openxr_file")
    if openxr_path:
        weights = openxr_file_frame(
            load_openxr_file(openxr_path), hou.frame(),
            node.evalParm("openxr_file_start"), hou.fps())
        for name, weight in zip(FACE_SHAPE_NAMES, weights):
            if weight:
                face_shapes[name] = face_shapes.get(name, 0.0) + float(weight)

    return {
        "seed": int(node.evalParm("seed")),
        "strength": float(node.evalParm("strength")),
        "exp_seed": expression["seed"],
        "exp_strength": expression["strength"],
        "identity_offsets": identity_offsets,
        "expression_offsets": expression["offsets"],
        "rotations": rotations,
        "translation": translation,
        "semantic_identity": identity_vector,
        "semantic_strength": semantic_strength,
        "semantic_expression": expression["semantic_vector"],
        "semantic_expression_strength": expression["semantic_strength"],
        "face_shapes": face_shapes,
        "warnings": warnings,
        "file_identity": from_file.get("identity"),
        "file_expression": from_file.get("expression"),
    }


def build_geometry(geo, node):
    """Writes the head into geo and returns warnings for the node to show."""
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
    if params["file_identity"] is not None:
        identity = identity + params["file_identity"]
    if params["file_expression"] is not None:
        expression = expression + params["file_expression"]
    verts = np.ascontiguousarray(
        generate(model, identity, expression,
                 params["rotations"], params["translation"], params["face_shapes"]),
        dtype=np.float32)
    geo.copy(_template_geometry())
    geo.setPointFloatAttribValuesFromString("P", verts)
    for name, values in (
            (IDENTITY_ATTRIB, identity),
            (EXPRESSION_ATTRIB, expression),
            (FACE_SHAPES_ATTRIB, [params["face_shapes"].get(shape, 0.0)
                                  for shape in FACE_SHAPE_NAMES]),
            (ROTATIONS_ATTRIB, np.ravel([params["rotations"][model.joint_names.index(joint)]
                                         for joint in JOINT_PARMS]))):
        geo.addArrayAttrib(hou.attribType.Global, name, hou.attribData.Float, 1)
        geo.setGlobalAttribValue(name, [float(value) for value in values])
    return params["warnings"]

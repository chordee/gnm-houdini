"""Core logic for the GNM Body HDAs. Callable headlessly via hython."""

import collections
import functools
import heapq

import hou
import numpy as np

import gnm_hda
from gnm.shape import gnm_common
from gnm.shape import gnm_numpy

IDENTITY_MULTIPARM_GROUPS = {
    "skel": "skeleton", "body": "body", "face": "face", "teeth": "teeth", "hand": "hand",
}
_BONE_PREFIX = "skel_"
_EYES = ("left_eye", "right_eye")


@functools.cache
def get_model():
    if not hasattr(gnm_numpy.GNMVariant, "BODY"):
        raise RuntimeError(
            "This GNM clone has no body model. Update the clone at GNM_REPO to"
            " commit fb0cc00 or later (see README, Requirements).")
    return gnm_hda.load_model(gnm_numpy.GNMVariant.BODY)


def identity_slices(model):
    # Skeleton components are named after joints (skel_left_knee), not numbered.
    return gnm_hda.group_slices(
        [_BONE_PREFIX + "0" if name.startswith(_BONE_PREFIX) else name
         for name in model.identity_names])


def bone_names(model):
    return [name.removeprefix(_BONE_PREFIX) for name in model.identity_names
            if name.startswith(_BONE_PREFIX)]


def compose_identity(model, seed, strength, offsets, bone_lengths):
    """bone_lengths maps a bone to its change in length; 0.1 is 10% longer."""
    slices = identity_slices(model)
    identity = gnm_hda.apply_offsets(
        gnm_hda.identity_from_seed(model, seed, strength), slices, offsets)
    # The seed and offsets are independent values. The model takes bone lengths,
    # and this mapping makes them vary together as they do in people.
    skeleton = slices["skel"]
    identity[skeleton] = identity[skeleton] @ np.asarray(model.skeletal_pca_mapping)
    for i, name in enumerate(bone_names(model)):
        identity[skeleton.start + i] += bone_lengths.get(name, 0.0)
    return identity


def generate(model, identity, expression):
    # GNM's bases are float32. Float64 inputs make numpy convert them every call.
    return model.vertex_positions_bind_pose(
        np.asarray(identity, dtype=np.float32), np.asarray(expression, dtype=np.float32))


@functools.cache
def _template_geometry():
    model = get_model()
    geo = gnm_hda.template_geometry(model)
    points = geo.points()
    for name, weights in zip(model.vertex_group_names, np.asarray(model.vertex_groups)):
        # The expression_basis_* groups are soft training masks, not regions.
        if np.isin(weights, (0, 1)).all():
            geo.createPointGroup(name).add([points[i] for i in np.flatnonzero(weights)])
    return geo


def _read_identity(model, node, warnings):
    offsets = gnm_hda.read_identity_offsets(
        node, identity_slices(model), IDENTITY_MULTIPARM_GROUPS, warnings)
    return compose_identity(
        model, int(node.evalParm("seed")), float(node.evalParm("strength")), offsets,
        {name: float(node.evalParm("bone_" + name)) for name in bone_names(model)})


def _skin_uvs(model, scale=1.0, offset=(0.0, 0.0)):
    """Returns the UV and the point of every quad corner, with tile 1001 moved."""
    uvs = np.array(model.quad_uvs_udim, dtype=float).reshape(-1, 2)
    skin = uvs[:, 0] < 1
    uvs[skin] = uvs[skin] * scale + offset
    return uvs, np.asarray(model.quads).ravel()


@functools.cache
def head_points():
    """Returns the body's point for each point of GNM Head.

    Both models have the same head mesh with its points in a different order.
    Their UVs match, except that the body holds the head's skin at half size in
    the top-left quarter of tile 1001.
    """
    head = gnm_hda.get_model()
    head_uvs, head_corners = _skin_uvs(head, 0.5, (0.0, 0.5))
    body_uvs, body_corners = _skin_uvs(get_model())

    def keys(uvs, shift=(0, 0)):
        cells = np.rint(uvs * 1e5).astype(np.int64) + shift
        return cells[:, 0] * 10**7 + cells[:, 1]

    order = np.argsort(keys(body_uvs))
    body_keys = keys(body_uvs)[order]
    points = np.full(head.num_vertices, -1)
    # Equal UVs can round into neighboring cells, so look in those too.
    for shift in np.ndindex(3, 3):
        wanted = keys(head_uvs, np.subtract(shift, 1))
        rows = np.minimum(np.searchsorted(body_keys, wanted), len(body_keys) - 1)
        found = body_keys[rows] == wanted
        points[head_corners[found]] = body_corners[order[rows[found]]]
    if points.min() < 0 or len(np.unique(points)) != len(points):
        raise RuntimeError("The UVs of GNM Head and GNM Body no longer match, so the head"
                           " cannot drive the body. Use the GNM commit in the README.")
    return points


def _read_head(head, name, size):
    """Returns a detail attribute of a GNM Head's output."""
    attrib = head.findGlobalAttrib(name)
    value = () if attrib is None else head.attribValue(attrib)
    if not isinstance(value, tuple) or len(value) != size:
        raise ValueError(
            f"The input has no {name} detail attribute with {size} values. Connect a GNM"
            " Head node. If the head was cached to a file, cache it again.")
    value = np.array(value)
    if value.dtype.kind not in "if" or not np.isfinite(value).all():
        raise ValueError(
            f"The input's {name} detail attribute has values that are not finite numbers."
            " If the head was cached to a file, cache it again.")
    return value


def _distances(vertices, edges, sources):
    """Returns each vertex's distance along the edges to the nearest source."""
    neighbors = collections.defaultdict(list)
    lengths = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
    for (a, b), length in zip(edges.tolist(), lengths.tolist()):
        neighbors[a].append((b, length))
        neighbors[b].append((a, length))
    distances = np.full(len(vertices), np.inf)
    distances[sources] = 0
    queue = [(0.0, source) for source in np.asarray(sources).tolist()]
    while queue:
        distance, vertex = heapq.heappop(queue)
        if distance > distances[vertex]:
            continue
        for other, length in neighbors[vertex]:
            if distance + length < distances[other]:
                distances[other] = distance + length
                heapq.heappush(queue, (distance + length, other))
    return distances


@functools.cache
def neck_positions():
    """Returns where each point of GNM Head is on the neck: 0 at the base, where
    its mesh ends, to 1 at the jaw line and everywhere above it."""
    model = get_model()
    vertices = np.asarray(model.template_vertex_positions, dtype=float)
    quads = np.asarray(model.quads)
    edges = np.unique(np.sort(np.concatenate(
        [quads[:, [i, (i + 1) % 4]] for i in range(4)]), axis=1), axis=0)
    in_head = np.zeros(len(vertices), dtype=bool)
    in_head[head_points()] = True
    crossing = edges[in_head[edges].sum(axis=1) == 1]
    base = np.unique(crossing[in_head[crossing]])

    # The jaw line runs from just under the chin up to the base of the skull.
    chin = vertices[np.asarray(model.vertex_group("chin_region")) == 1]
    jaw_line = chin[:, 1].min() - 0.004 + 0.37 * (chin[:, 2].mean() - vertices[:, 2])
    neck = (in_head & (np.asarray(model.vertex_group("skin_exterior")) == 1)
            & (vertices[:, 1] < jaw_line))
    edges = edges[in_head[edges].all(axis=1)]
    from_base = _distances(vertices, edges, base)[neck]
    from_jaw = _distances(vertices, edges, np.flatnonzero(in_head & ~neck))[neck]
    positions = np.ones(len(vertices))
    positions[neck] = from_base / (from_base + from_jaw)
    return positions[head_points()]


@functools.lru_cache(maxsize=4)
def _head_shape(body_identity, head_identity):
    """Returns how far the head's shape is from the body's own at each point of
    GNM Head, and the eye joints that fit it.

    The head goes where the body has its own, so the neck keeps its length.
    """
    body_identity = np.frombuffer(body_identity, dtype=np.float32)
    head_identity = np.array(head_identity, dtype=np.float32)
    model = gnm_hda.get_model()
    own = generate(get_model(), body_identity, np.zeros(model.expression_dim))[head_points()]
    shape = generate(model, head_identity, np.zeros(model.expression_dim))
    shift = (own - shape)[neck_positions() == 1].mean(axis=0)
    joints = np.asarray(model.joint_positions_bind_pose(head_identity))
    return shape + shift - own, joints[[model.joint_names.index(eye) for eye in _EYES]] + shift


def _read_head_shape(node, head, identity):
    """Returns _head_shape of the connected head, or None when it is not used."""
    if head is None or not node.evalParm("head_shape"):
        return None
    head_identity = _read_head(
        head, gnm_hda.IDENTITY_ATTRIB, gnm_hda.get_model().identity_dim)
    return _head_shape(identity.astype(np.float32).tobytes(), tuple(head_identity))


def build_geometry(geo, node, head=None):
    """Writes the rest body into geo and returns warnings for the node to show.

    head is the output of a GNM Head whose face the body follows.
    """
    model = get_model()
    warnings = []
    identity = _read_identity(model, node, warnings)
    expression_parms = gnm_hda.read_expression(model, node, warnings)
    shape_weights = ()
    if head is not None and node.evalParm("head_expression"):
        shape_weights = _read_head(
            head, gnm_hda.FACE_SHAPES_ATTRIB, len(gnm_hda.FACE_SHAPE_NAMES))
        expression_parms["strength"] = 0.0  # the head replaces the random expression
        expression = (gnm_hda.compose_expression(model, **expression_parms)
                      + _read_head(head, gnm_hda.EXPRESSION_ATTRIB, model.expression_dim))
    else:
        expression = gnm_hda.compose_expression(model, **expression_parms)
    verts = np.ascontiguousarray(generate(model, identity, expression), dtype=np.float32)
    for name, weight in zip(gnm_hda.FACE_SHAPE_NAMES, shape_weights):
        if weight:
            verts[head_points()] += np.float32(weight) * gnm_hda.face_shape_basis()[name]
    head_shape = _read_head_shape(node, head, identity)
    if head_shape is not None:
        ramp = node.parm("neck_blend").evalAsRamp()
        weights = np.ones((len(neck_positions()), 1), dtype=np.float32)
        neck = neck_positions() < 1
        weights[neck, 0] = [ramp.lookup(x) for x in neck_positions()[neck].tolist()]
        verts[head_points()] += weights * head_shape[0]
    geo.copy(_template_geometry())
    geo.setPointFloatAttribValuesFromString("P", verts)
    return warnings


def build_skeleton(geo, node, head=None):
    """Writes the rest skeleton into geo as KineFX joints and returns warnings."""
    return _build_skeleton(geo, node, head, turn=False)


def build_animated_skeleton(geo, node, head=None):
    """Writes the rest skeleton with its neck, head, and eyes turned like head's."""
    return _build_skeleton(geo, node, head, turn=True)


def _build_skeleton(geo, node, head, turn):
    model = get_model()
    warnings = []
    identity = _read_identity(model, node, warnings).astype(np.float32)
    joints = np.asarray(model.joint_positions_bind_pose(identity))
    head_shape = _read_head_shape(node, head, identity)
    if head_shape is not None:
        joints = joints.copy()
        joints[[model.joint_names.index(eye) for eye in _EYES]] = head_shape[1]
    axes = np.asarray(model.bone_aligned_template_joint_orientations)
    if turn and head is not None and node.evalParm("head_rotation"):
        rotations = np.zeros((model.num_joints, 3), dtype=np.float32)
        rotations[[model.joint_names.index(name) for name in gnm_hda.JOINT_PARMS]] = _read_head(
            head, gnm_hda.ROTATIONS_ATTRIB, 3 * len(gnm_hda.JOINT_PARMS)).reshape(-1, 3)
        # The head turns its joints about the world axes, the body about the bones.
        posed = np.asarray(model.joint_transforms_world(
            joints, model.world_aligned_to_bone_aligned_rotations(rotations),
            np.zeros(3, dtype=np.float32)))
        joints, axes = posed[:, :3, 3], posed[:, :3, :3] @ axes
    geo.clear()  # a Python SOP starts from a copy of its input, the head's mesh
    points = geo.createPoints(joints.tolist())
    bones = [(points[parent], points[joint])
             for joint, parent in enumerate(model.joint_parent_indices) if parent >= 0]
    geo.createPolygons(bones, False)  # open: two-point bones, as KineFX draws them
    name = geo.addAttrib(hou.attribType.Point, "name", "")
    geo.setPointStringAttribValues(name.name(), list(model.joint_names))
    transform = geo.addAttrib(hou.attribType.Point, "transform", (0.0,) * 9)
    transform.setOption("type", "matrix")
    # GNM keeps a joint's axes in columns, Houdini in rows.
    geo.setPointFloatAttribValues(
        transform.name(), axes.transpose(0, 2, 1).ravel().tolist())
    return warnings


def _joint_frames(model, geo, label):
    """Returns joint positions and axes (in rows) of a skeleton, in model order."""
    for name in ("name", "transform"):
        if geo.findPointAttrib(name) is None:
            raise ValueError(f"The {label} has no {name} point attribute.")
    point_names = geo.pointStringAttribValues("name")
    rows = {name: i for i, name in enumerate(point_names)}
    missing = [name for name in model.joint_names if name not in rows]
    if missing:
        raise ValueError(
            f"The {label} has no joint named {', '.join(missing[:5])}"
            f"{' and others' if len(missing) > 5 else ''}. It must be GNM Body's skeleton.")
    counts = collections.Counter(point_names)
    repeated = [name for name in model.joint_names if counts[name] > 1]
    if repeated:
        raise ValueError(f"The {label} has more than one joint named {', '.join(repeated[:5])}"
                         f"{' and others' if len(repeated) > 5 else ''}.")
    order = [rows[name] for name in model.joint_names]
    positions = np.reshape(geo.pointFloatAttribValues("P"), (-1, 3))[order]
    axes = np.reshape(geo.pointFloatAttribValues("transform"), (-1, 3, 3))[order]
    for attribute, values in (("P", positions), ("transform", axes)):
        finite = np.isfinite(values.reshape(len(order), -1)).all(axis=1)
        if not finite.all():
            raise ValueError(f"The {label} has a NaN or infinite {attribute} on"
                             f" {model.joint_names[np.argmin(finite)]}.")
    scaled = np.abs(axes @ axes.transpose(0, 2, 1) - np.eye(3)).max(axis=(1, 2)) > 1e-3
    bad = scaled | (np.linalg.det(axes) < 0)
    if bad.any():
        raise ValueError(
            f"The {label} scales, shears, or mirrors {model.joint_names[np.argmax(bad)]}."
            " GNM Body's joints can only turn"
            " and move; set bone lengths on the GNM Body node.")
    return positions, axes


def deform_geometry(geo, node, mesh, rest, pose):
    """Poses geo, a copy of the rest mesh, from the rest skeleton to pose."""
    model = get_model()
    # Imported once get_model has checked the clone: older ones lack this module.
    from gnm.shape import gnm_deformation_rig
    if mesh.intrinsicValue("pointcount") != model.num_vertices:
        raise ValueError(
            f"The rest mesh has {mesh.intrinsicValue('pointcount')} points, but GNM Body"
            f" has {model.num_vertices}. Its points can move, but not be added or removed.")
    rest_joints, rest_axes = _joint_frames(model, rest, "rest skeleton")
    joints, axes = _joint_frames(model, pose, "animated skeleton")

    # GNM's rotations turn the world axes, so take each joint's turn since rest.
    turns = axes.transpose(0, 2, 1) @ rest_axes
    transforms = np.tile(np.eye(4), (len(joints), 1, 1))
    transforms[:, :3, :3] = turns
    transforms[:, :3, 3] = joints
    parents = np.asarray(model.joint_parent_indices)
    local = turns.copy()
    local[1:] = turns[parents[1:]].transpose(0, 2, 1) @ turns[1:]

    rig = model.deformation_rig
    skinning = gnm_deformation_rig.deformation_joint_transforms_world(
        joint_transforms=transforms.astype(np.float32),
        rotations=np.asarray(gnm_common.rotation_matrix_to_axis_angles(local), np.float32),
        bone_aligned_template_joint_orientations=
            model.bone_aligned_template_joint_orientations,
        deformation_rig=rig)
    verts = gnm_common.apply_linear_blend_skinning_with_transforms(
        local_vertices=np.reshape(mesh.pointFloatAttribValues("P"), (-1, 3)).astype(np.float32),
        joint_positions=rest_joints[rig.control_joint_indices].astype(np.float32),
        joint_transforms_world_local=skinning,
        skinning_weights=np.asarray(rig.skinning_weights))
    geo.setPointFloatAttribValuesFromString("P", np.ascontiguousarray(verts, np.float32))
    if geo.findPointAttrib("N") or geo.findVertexAttrib("N"):
        return ["The normals (N) are still those of the rest mesh. Add a Normal node after this one."]
    return []

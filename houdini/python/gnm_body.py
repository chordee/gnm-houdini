"""Core logic for the GNM Body HDA. Callable headlessly via hython."""

import functools

import hou
import numpy as np

import gnm_hda
from gnm.shape import gnm_numpy

IDENTITY_MULTIPARM_GROUPS = {
    "skel": "skeleton", "body": "body", "face": "face", "teeth": "teeth", "hand": "hand",
}
_BONE_PREFIX = "skel_"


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


def build_geometry(geo, node):
    """Writes the rest body into geo and returns warnings for the node to show."""
    model = get_model()
    warnings = []
    offsets = gnm_hda.read_identity_offsets(
        node, identity_slices(model), IDENTITY_MULTIPARM_GROUPS, warnings)
    identity = compose_identity(
        model, int(node.evalParm("seed")), float(node.evalParm("strength")), offsets,
        {name: float(node.evalParm("bone_" + name)) for name in bone_names(model)})
    expression = gnm_hda.compose_expression(
        model, **gnm_hda.read_expression(model, node, warnings))
    verts = np.ascontiguousarray(generate(model, identity, expression), dtype=np.float32)
    geo.copy(_template_geometry())
    geo.setPointFloatAttribValuesFromString("P", verts)
    return warnings

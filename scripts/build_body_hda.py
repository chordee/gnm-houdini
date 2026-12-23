"""Build the GNM Body and GNM Body Deform HDAs. Run with hython.

Usage:
  hython scripts/build_body_hda.py <output_directory>
"""

import os
import sys

import hou

import build_hda
import gnm_body

# A bone is named after the joint at its far end. These labels name the bone.
BONE_LABELS = {
    "spine_1": "Lower Spine", "spine_2": "Middle Spine", "spine_3": "Upper Spine",
    "neck": "Chest to Neck", "head": "Neck to Head",
    "shoulder": "Chest to Collarbone", "arm": "Collarbone", "elbow": "Upper Arm",
    "hand": "Forearm", "leg": "Hip Width", "knee": "Thigh", "foot": "Shin",
    "toe_base": "Foot",
}


def _bone_label(name):
    if name in BONE_LABELS:
        return BONE_LABELS[name]
    side, part = name.split("_", 1)
    return side.title() + " " + BONE_LABELS.get(
        part, part.removeprefix("hand_").replace("_", " ").title())


def _bone_group(name):
    if name in BONE_LABELS:
        return "Torso"
    side, part = name.split("_", 1)
    if part.startswith("hand_"):
        return side.title() + " Fingers"
    return side.title() + (" Arm" if part in ("shoulder", "arm", "elbow", "hand") else " Leg")


def _bones_folder(model):
    folder = hou.FolderParmTemplate(
        "bones_folder", "Bone Lengths", folder_type=hou.folderType.Collapsible)
    groups = {}
    for name in gnm_body.bone_names(model):
        group = _bone_group(name)
        if group not in groups:
            groups[group] = hou.FolderParmTemplate(
                "bones_" + group.lower().replace(" ", "_"), group,
                folder_type=hou.folderType.Collapsible)
        groups[group].addParmTemplate(hou.FloatParmTemplate(
            "bone_" + name, _bone_label(name), 1, default_value=(0.0,),
            min=-0.5, max=0.5, min_is_strict=False, max_is_strict=False,
            help=f"Change in length of the bone that ends at {name}. 0.1 is 10% longer."))
    for group in groups.values():
        folder.addParmTemplate(group)
    return folder


def parameter_templates(model):
    slices = gnm_body.identity_slices(model)
    sizes = {prefix: s.stop - s.start for prefix, s in slices.items()}
    identity = hou.FolderParmTemplate("identity_folder", "Identity")
    identity.addParmTemplate(hou.IntParmTemplate("seed", "Seed", 1, default_value=(0,)))
    identity.addParmTemplate(build_hda.strength_parm("strength", "Strength", default=1.0))
    for prefix, base in gnm_body.IDENTITY_MULTIPARM_GROUPS.items():
        identity.addParmTemplate(
            build_hda.multiparm_block(base, base.title(), sizes[prefix]))
    for i in range(sizes["eyes"]):
        identity.addParmTemplate(build_hda.slider(f"eyes_val{i}", f"Eyeball {i}"))
    identity.addParmTemplate(_bones_folder(model))
    head = hou.FolderParmTemplate("head_input_folder", "Head Input")
    head.addParmTemplate(hou.ToggleParmTemplate(
        "head_expression", "Expression", default_value=True,
        help="Use the expression and Face Shapes of the connected GNM Head in place of"
             " the random expression."))
    head.addParmTemplate(hou.ToggleParmTemplate(
        "head_rotation", "Head and Eye Rotation", default_value=False,
        help="Turn the neck, head, and eyes of the Animated Skeleton output like those of"
             " the connected GNM Head."))
    head.addParmTemplate(hou.ToggleParmTemplate(
        "head_shape", "Head Shape", default_value=False,
        help="Use the shape of the connected GNM Head in place of the body's own head."))
    # A cubic Bezier with these keys is the smooth step 3x^2 - 2x^3.
    keys = ((0, 0), (1 / 3, 0), (2 / 3, 1), (1, 1))
    head.addParmTemplate(hou.RampParmTemplate(
        "neck_blend", "Neck Blend", hou.rampParmType.Float, default_value=len(keys),
        tags={"rampfloatdefault": " ".join(
            f"{i}pos ( {x:.6g} ) {i}value ( {y} ) {i}interp ( bezier )"
            for i, (x, y) in enumerate(keys, 1))},
        disable_when="{ head_shape == 0 }",
        help="How much of the head's shape the neck takes, from its base (left) to the"
             " jaw line (right). Keep the left end at 0 and the right end at 1."))
    return identity, build_hda.expression_folder(model), head


if __name__ == "__main__":
    build_hda.build_asset(os.path.join(sys.argv[1], "gnm.gnm_body.1.0.hda"),
                          "gnm_body", "GNM Body", "gnm_body",
                          parameter_templates(gnm_body.get_model()),
                          outputs=(("build_geometry", "Rest Body", (0,)),
                                   ("build_skeleton", "Rest Skeleton", (0,)),
                                   ("build_animated_skeleton", "Animated Skeleton", (0,))),
                          inputs=("GNM Head (optional)",))
    build_hda.build_asset(os.path.join(sys.argv[1], "gnm.gnm_body_deform.1.0.hda"),
                          "gnm_body_deform", "GNM Body Deform", "gnm_body", (),
                          outputs=(("deform_geometry", "Posed Body", (0, 1, 2)),),
                          inputs=("Rest Body", "Rest Skeleton", "Animated Skeleton"),
                          min_inputs=3)

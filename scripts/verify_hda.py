"""Fresh-session verification of the built HDA. Run with hython.

Requires GNM_HOUDINI, GNM_REPO, HOUDINI_PACKAGE_DIR to be set so the
package provides PYTHONPATH and hpath, like a real user session.
"""

import json
import os
import sys
import tempfile

import numpy as np

import hou

import gnm_hda

EXPECTED_TOP_PARMS = {
    "seed", "strength", "head_components", "eyes_val0", "eyes_val1",
    "eyes_val2", "teeth_components", "exp_seed", "exp_strength",
    "lefteye_components", "righteye_components", "lowerface_components",
    "tongue_components", "iris_val", "neck_rotx", "head_rotx",
    "lefteye_rotx", "righteye_rotx", "translationx",
    "semantic_gender", "semantic_ethnicity", "semantic_seed",
    "semantic_strength", "semantic_expression_label",
    "semantic_expression_seed", "semantic_expression_strength",
    "gnm_file", "gnm_file_start", "gnm_file_exp_strength", "gnm_file_smooth",
    "openxr_file", "openxr_file_start",
    "fit_server", "fit_plate", "fit_camera", "fit_range1", "fit_range2", "fit_output",
    "fit_accurate", "fit_force", "fit_run", "fit_cancel", "fit_status", "fit_job",
} | {f"shape_{name}" for names in gnm_hda.FACE_SHAPES.values() for name in names}


def main():
    if not __debug__:
        sys.exit("verify_hda checks with assert, which Python skips under -O or"
                 " PYTHONOPTIMIZE. Run it without them.")
    geo_node = hou.node("/obj").createNode("geo", "verify")
    head = geo_node.createNode("gnm::gnm_head::1.0")

    names = {p.name() for p in head.parms()}
    missing = EXPECTED_TOP_PARMS - names
    assert not missing, f"missing parms: {sorted(missing)}"

    head.cook(force=True)
    geo = head.geometry()
    assert geo.intrinsicValue("pointcount") == 17821, geo.intrinsicValue("pointcount")
    assert geo.intrinsicValue("primitivecount") == 17662

    uv_attrib = geo.findVertexAttrib("uv")
    assert uv_attrib is not None, "uv vertex attribute missing"
    assert uv_attrib.size() == 3, f"expected 3-float uv attribute, got size {uv_attrib.size()}"
    model = gnm_hda.get_model()
    expected_uv = np.asarray(model.quad_uvs_udim, dtype=float)[0, 0]
    actual_uv = geo.iterPrims()[0].vertices()[0].attribValue("uv")
    assert np.allclose(actual_uv[:2], expected_uv, atol=1e-6), (
        f"expected first vertex uv {expected_uv.tolist()}, got {actual_uv}"
    )
    all_uvs = np.array(geo.vertexFloatAttribValues("uv")).reshape(-1, 3)
    tiles = set((1001 + np.floor(all_uvs[:, 0])).astype(int).tolist())
    assert tiles == set(range(1001, 1008)), f"unexpected UDIM tiles: {sorted(tiles)}"

    assert head.parm("semantic_strength").eval() == 0.0
    assert head.parm("semantic_expression_strength").eval() == 0.0

    default_pos = np.array(geo.pointFloatAttribValues("P"))

    head.parm("head_components").set(1)
    head.parm("head_val0").set(2.0)
    head.cook(force=True)
    offset_pos = np.array(head.geometry().pointFloatAttribValues("P"))
    assert np.abs(offset_pos - default_pos).max() > 1e-4, "head_val0 had no effect"

    head.parm("head_enable0").set(0)
    head.cook(force=True)
    disabled_pos = np.array(head.geometry().pointFloatAttribValues("P"))
    assert np.allclose(disabled_pos, default_pos, atol=1e-6), "enable toggle had no effect"

    head.parm("head_enable0").set(1)
    head.parm("head_val0").set(0.0)
    size = gnm_hda.group_slices(gnm_hda.get_model().identity_names)["head"]
    size = size.stop - size.start
    head.parm("head_components").set(size + 1)
    head.cook(force=True)
    warnings = [w for n in [head, *head.allSubChildren()] for w in n.warnings()]
    assert any(f"model has only {size}" in w for w in warnings), (
        f"no warning for {size + 1} Head components: {warnings}")
    head.parm("head_components").set(1)
    head.parmTuple("translation").set((0.25, 0.0, 0.0))
    head.cook(force=True)
    moved_pos = np.array(head.geometry().pointFloatAttribValues("P")).reshape(-1, 3)
    delta = moved_pos - default_pos.reshape(-1, 3)
    assert np.allclose(delta, [0.25, 0.0, 0.0], atol=1e-5), "translation mismatch"

    head.parmTuple("translation").set((0.0, 0.0, 0.0))
    for strength, menu in (
        ("semantic_strength", "semantic_gender"),
        ("semantic_strength", "semantic_ethnicity"),
        ("semantic_expression_strength", "semantic_expression_label"),
    ):
        head.parm(strength).set(1.0)
        positions = []
        for item in (0, 1):
            head.parm(menu).set(item)
            positions.append(np.array(head.geometry().pointFloatAttribValues("P")))
        assert np.abs(positions[0] - default_pos).max() > 1e-4, f"{strength} had no effect"
        assert np.abs(positions[1] - positions[0]).max() > 1e-4, f"{menu} had no effect"
        head.parm(strength).set(0.0)

    neutral_pos = np.array(head.geometry().pointFloatAttribValues("P"))
    for names in gnm_hda.FACE_SHAPES.values():
        for name in names:
            head.parm("shape_" + name).set(1.0)
            shape_pos = np.array(head.geometry().pointFloatAttribValues("P"))
            assert np.abs(shape_pos - neutral_pos).max() > 1e-4, f"shape_{name} had no effect"
            head.parm("shape_" + name).set(0.0)

    with tempfile.TemporaryDirectory() as directory:
        gnm_path = os.path.join(directory, "params.npz")
        np.savez(gnm_path, translation=[[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]])
        openxr_path = os.path.join(directory, "weights.json")
        with open(openxr_path, "w", encoding="utf-8") as f:
            json.dump({"fps": hou.fps(), "frames": [
                {"weights": {}}, {"weights": {"jaw_drop": 1.0}}]}, f)
        for parm, path in (("gnm_file", gnm_path), ("openxr_file", openxr_path)):
            head.parm(parm).set(path)
            positions = []
            for frame in (1, 2):
                hou.setFrame(frame)
                positions.append(np.array(head.geometry().pointFloatAttribValues("P")))
            assert np.allclose(positions[0], neutral_pos, atol=1e-6), f"{parm} frame 1 changed the head"
            assert np.abs(positions[1] - positions[0]).max() > 1e-3, f"{parm} did not follow the frame"
            head.parm(parm).set("")
        hou.setFrame(1)

    print("verify_hda: all checks passed")


if __name__ == "__main__":
    main()

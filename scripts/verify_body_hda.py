"""Fresh-session verification of the built GNM Body HDAs. Run with hython.

Requires GNM_HOUDINI, GNM_REPO, HOUDINI_PACKAGE_DIR to be set so the
package provides PYTHONPATH and hpath, like a real user session.
"""

import sys

import numpy as np

import hou

import gnm_body


def main():
    if not __debug__:
        sys.exit("verify_body_hda checks with assert, which Python skips under -O or"
                 " PYTHONOPTIMIZE. Run it without them.")
    geo_node = hou.node("/obj").createNode("geo", "verify")
    body = geo_node.createNode("gnm::gnm_body::1.0")
    geo = body.geometry()
    assert geo.intrinsicValue("pointcount") == 37105, geo.intrinsicValue("pointcount")
    assert geo.intrinsicValue("primitivecount") == 37000

    uvs = np.array(geo.vertexFloatAttribValues("uv")).reshape(-1, 3)
    tiles = set((1001 + np.floor(uvs[:, 0])).astype(int).tolist())
    assert tiles == set(range(1001, 1008)), f"unexpected UDIM tiles: {sorted(tiles)}"
    assert geo.findPointGroup("left_hand") is not None, "point groups missing"

    assert body.outputLabels() == ("Rest Body", "Rest Skeleton", "Animated Skeleton"), (
        body.outputLabels())
    assert body.type().minNumInputs() == 0 and len(body.inputLabels()) == 1, (
        body.inputLabels())
    skeleton = body.geometry(1)
    assert skeleton.intrinsicValue("pointcount") == 64
    assert skeleton.findPointAttrib("transform").qualifier() == "Matrix"

    height = geo.boundingBox().sizevec()[1]
    assert 1.3 < height < 2.2, f"the default body is {height} m tall"
    missing = [name for name in gnm_body.bone_names(gnm_body.get_model())
               if body.parm("bone_" + name) is None]
    assert not missing, f"bones without a parameter: {missing}"

    head = geo_node.createNode("gnm::gnm_head::1.0")
    head.setParms({"shape_jaw_drop": 1, "head_rotx": 30})
    closed = np.array(geo.pointFloatAttribValues("P")).reshape(-1, 3)
    body.setInput(0, head)
    opened = np.array(body.geometry().pointFloatAttribValues("P")).reshape(-1, 3)
    body.parm("head_rotation").set(1)
    rest_eye, eye = (next(np.array(p.position()) for p in body.geometry(i).points()
                          if p.attribValue("name") == "left_eye") for i in (1, 2))
    body.parm("head_rotation").set(0)
    assert body.parm("neck_blend").evalAsRamp().values() == (0, 0, 1, 1), "wrong Neck Blend default"
    body.setInput(0, None)
    assert np.linalg.norm(eye - rest_eye) > 0.03, "the head does not turn the body's head"
    assert (closed - opened)[:, 1].max() > 0.01, "the head does not open the body's mouth"

    pose = geo_node.createNode("kinefx::rigpose")
    pose.setInput(0, body, 1)
    deform = geo_node.createNode("gnm::gnm_body_deform::1.0")
    assert deform.inputLabels() == ("Rest Body", "Rest Skeleton", "Animated Skeleton"), (
        deform.inputLabels())
    for i, (source, output) in enumerate(((body, 0), (body, 1), (pose, 0))):
        deform.setInput(i, source, output)
    rest = np.array(geo.pointFloatAttribValues("P"))
    posed = np.array(deform.geometry().pointFloatAttribValues("P"))
    assert np.allclose(posed, rest, atol=1e-5), "the rest pose moved the mesh"
    pose.parm("transformations").set(1)
    pose.parm("group0").set("@name=left_elbow")
    pose.parm("r0y").set(-60)
    posed = np.array(deform.geometry().pointFloatAttribValues("P"))
    model = gnm_body.get_model()
    rotations = np.zeros((model.num_joints, 3), np.float32)
    rotations[model.joint_names.index("left_elbow"), 1] = np.deg2rad(-60)
    identity = gnm_body.compose_identity(
        model, body.evalParm("seed"), body.evalParm("strength"), {}, {})
    expected = np.asarray(model(identity=identity.astype(np.float32), rotations=rotations))
    assert np.abs(expected.ravel() - rest).max() > 0.1, "the test pose does not move the mesh"
    assert np.allclose(posed, expected.ravel(), atol=1e-4), "Rig Pose does not match GNM"
    print("verify_body_hda: all checks passed")


if __name__ == "__main__":
    main()

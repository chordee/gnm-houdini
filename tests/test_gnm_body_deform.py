import unittest

import hou
import numpy as np

import gnm_body
import gnm_hda


def positions(geo):
    return np.reshape(geo.pointFloatAttribValues("P"), (-1, 3))


class GnmBodyDeformTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        hou.hda.installFile("houdini/otls/gnm.gnm_body.1.0.hda")
        hou.hda.installFile("houdini/otls/gnm.gnm_body_deform.1.0.hda")
        cls.model = gnm_body.get_model()
        cls.identity = gnm_body.compose_identity(
            cls.model, 4, 1.0, {}, {}).astype(np.float32)
        cls.expression = gnm_hda.expression_from_seed(cls.model, 2, 1.0).astype(np.float32)

    def setUp(self):
        self.geo_node = hou.node("/obj").createNode("geo")
        self.addCleanup(self.geo_node.destroy)
        self.body = self.geo_node.createNode("gnm::gnm_body::1.0")
        self.body.setParms({"seed": 4, "strength": 1, "exp_seed": 2, "exp_strength": 1})
        self.mesh, self.rest = (hou.Geometry(self.body.geometry(i)) for i in (0, 1))

    def posed_skeleton(self, rotations, translation=(0, 0, 0)):
        frames = np.asarray(self.model.get_posed_joint_transforms(
            self.identity, np.float32(rotations), np.float32(translation)))
        geo = hou.Geometry(self.rest)
        geo.setPointFloatAttribValues("P", frames[:, :3, 3].ravel().tolist())
        geo.setPointFloatAttribValues(
            "transform", frames[:, :3, :3].transpose(0, 2, 1).ravel().tolist())
        return geo

    def deform(self, pose, mesh=None):
        geo = hou.Geometry(mesh or self.mesh)
        warnings = gnm_body.deform_geometry(geo, None, mesh or self.mesh, self.rest, pose)
        return geo, warnings

    def connect(self, pose_node):
        deform = self.geo_node.createNode("gnm::gnm_body_deform::1.0")
        deform.setInput(0, self.body, 0)
        deform.setInput(1, self.body, 1)
        deform.setInput(2, pose_node)
        return deform

    def test_matches_gnm_in_random_full_body_poses(self):
        for seed in range(4):
            rng = np.random.default_rng(seed)
            rotations = rng.normal(size=(self.model.num_joints, 3)) * 0.5
            translation = rng.normal(size=3)
            expected = self.model(
                identity=self.identity, expression=self.expression,
                rotations=np.float32(rotations), translation=np.float32(translation))
            geo, warnings = self.deform(self.posed_skeleton(rotations, translation))
            np.testing.assert_allclose(positions(geo), expected, atol=1e-4)
            self.assertEqual(warnings, [])

    def test_node_follows_rig_pose(self):
        pose = self.geo_node.createNode("kinefx::rigpose")
        pose.setInput(0, self.body, 1)
        pose.parm("transformations").set(1)
        pose.parm("group0").set("@name=left_hand")
        pose.parm("r0z").setExpression("$F * 40")
        deform = self.connect(pose)
        for frame in (1, 2):
            hou.setFrame(frame)
            rotations = np.zeros((self.model.num_joints, 3), np.float32)
            rotations[self.model.joint_names.index("left_hand"), 2] = np.deg2rad(40 * frame)
            expected = self.model(
                identity=self.identity, expression=self.expression, rotations=rotations)
            np.testing.assert_allclose(positions(deform.geometry()), expected, atol=1e-4)
        hou.setFrame(1)

    def test_limb_twist_is_followed_below_180_degrees(self):
        def twisted(joint, degrees):
            rotations = np.zeros((self.model.num_joints, 3), np.float32)
            rotations[self.model.joint_names.index(joint), 2] = np.deg2rad(degrees)
            expected = self.model(
                identity=self.identity, expression=self.expression, rotations=rotations)
            return positions(self.deform(self.posed_skeleton(rotations))[0]), expected

        for joint in ("left_hand", "right_foot"):
            for degrees in (-179, 179):
                with self.subTest(joint=joint, degrees=degrees):
                    actual, expected = twisted(joint, degrees)
                    np.testing.assert_allclose(actual, expected, atol=1e-4)
            with self.subTest(joint=joint, degrees="past 180"):
                np.testing.assert_allclose(
                    twisted(joint, 190)[0], twisted(joint, -170)[1], atol=1e-4)

    def test_joints_are_matched_by_name(self):
        rotations = np.random.default_rng(0).normal(size=(self.model.num_joints, 3)) * 0.3
        pose = self.posed_skeleton(rotations)
        shuffled = hou.Geometry()
        shuffled.createPoints(positions(pose)[::-1].tolist())
        shuffled.addAttrib(hou.attribType.Point, "name", "")
        shuffled.addAttrib(hou.attribType.Point, "transform", (0.0,) * 9)
        shuffled.setPointStringAttribValues(
            "name", pose.pointStringAttribValues("name")[::-1])
        axes = np.reshape(pose.pointFloatAttribValues("transform"), (-1, 9))
        shuffled.setPointFloatAttribValues("transform", axes[::-1].ravel().tolist())
        np.testing.assert_allclose(
            positions(self.deform(shuffled)[0]), positions(self.deform(pose)[0]), atol=1e-6)

    def test_a_moved_joint_pulls_the_mesh(self):
        pose = hou.Geometry(self.rest)
        points = {p.attribValue("name"): p for p in pose.points()}
        for name in ("head", "left_eye", "right_eye"):
            points[name].setPosition(points[name].position() + hou.Vector3(0, 0.1, 0))
        moved = positions(self.deform(pose)[0]) - positions(self.mesh)
        teeth = self.model.vertex_group_mask("teeth")
        np.testing.assert_allclose(moved[teeth], np.tile([0, 0.1, 0], (teeth.sum(), 1)), atol=1e-3)
        np.testing.assert_allclose(moved[self.model.vertex_group_mask("left_hand")], 0, atol=1e-5)

    def test_edits_to_the_rest_mesh_are_kept(self):
        mesh = hou.Geometry(self.mesh)
        point = mesh.point(int(np.argmax(positions(mesh)[:, 1])))
        point.setPosition(point.position() + hou.Vector3(0, 0.05, 0))
        rotations = np.zeros((self.model.num_joints, 3))
        rotations[self.model.joint_names.index("head"), 1] = 0.7
        pose = self.posed_skeleton(rotations)
        moved = positions(self.deform(pose, mesh)[0]) - positions(self.deform(pose)[0])
        self.assertAlmostEqual(np.linalg.norm(moved[point.number()]), 0.05, places=4)
        self.assertEqual(np.count_nonzero(np.linalg.norm(moved, axis=1) > 1e-6), 1)

    def test_stale_normals_warn(self):
        for owner in (hou.attribType.Point, hou.attribType.Vertex):
            with self.subTest(owner):
                mesh = hou.Geometry(self.mesh)
                mesh.addAttrib(owner, "N", (0.0, 1.0, 0.0))
                warnings = self.deform(self.rest, mesh)[1]
                self.assertEqual(len(warnings), 1)
                self.assertIn("Normal node", warnings[0])

    def test_bad_inputs_are_explained(self):
        fewer = hou.Geometry(self.mesh)
        fewer.deletePoints([fewer.point(0)])
        with self.assertRaisesRegex(ValueError, "37104 points"):
            self.deform(self.rest, fewer)
        for message, edit in (
            ("no joint named left_knee", lambda geo: next(
                p for p in geo.points() if p.attribValue("name") == "left_knee"
            ).setAttribValue("name", "LeftLeg")),
            ("no transform point attribute",
             lambda geo: geo.findPointAttrib("transform").destroy()),
            ("scales, shears, or mirrors hips",
             lambda geo: geo.point(0).setAttribValue(
                 "transform", (2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0))),
            ("scales, shears, or mirrors hips",
             lambda geo: geo.point(0).setAttribValue(
                 "transform", (-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))),
            ("NaN or infinite P on hips",
             lambda geo: geo.point(0).setPosition((float("nan"), 0.0, 0.0))),
            ("NaN or infinite transform on hips",
             lambda geo: geo.point(0).setAttribValue(
                 "transform", (float("inf"),) + (0.0,) * 8)),
            ("more than one joint named hips",
             lambda geo: geo.createPoint().setAttribValue("name", "hips")),
        ):
            with self.subTest(message):
                pose = hou.Geometry(self.rest)
                edit(pose)
                with self.assertRaisesRegex(ValueError, "animated skeleton .*" + message):
                    self.deform(pose)

    def test_node_keeps_uvs_and_groups(self):
        deform = self.connect(self.geo_node.createNode("null"))
        deform.setInput(2, self.body, 1)
        geo = deform.geometry()
        self.assertIsNotNone(geo.findVertexAttrib("uv"))
        self.assertEqual(len(geo.pointGroups()), 50)


if __name__ == "__main__":
    unittest.main()

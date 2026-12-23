import importlib.util
import unittest
from unittest import mock

import hou
import numpy as np

import gnm_body
import gnm_hda


class GnmBodyTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        hou.hda.installFile("houdini/otls/gnm.gnm_body.1.0.hda")
        cls.model = gnm_body.get_model()
        cls.template = np.asarray(cls.model.template_vertex_positions)

    def setUp(self):
        self.geo_node = hou.node("/obj").createNode("geo")
        self.addCleanup(self.geo_node.destroy)
        self.node = self.geo_node.createNode("gnm::gnm_body::1.0")
        self.node.parm("strength").set(0)

    def positions(self):
        return np.array(self.node.geometry().pointFloatAttribValues("P")).reshape(-1, 3)

    def joints(self, bone_lengths=None, offsets=None, seed=0, strength=0.0):
        identity = gnm_body.compose_identity(
            self.model, seed, strength, offsets or {}, bone_lengths or {})
        joints = self.model.joint_positions_bind_pose(identity.astype(np.float32))
        return dict(zip(self.model.joint_names, np.asarray(joints)))

    def test_strength_zero_is_the_template(self):
        np.testing.assert_allclose(self.positions(), self.template, atol=1e-5)

    def test_output_matches_the_model_at_zero_pose(self):
        self.node.setParms({"seed": 4, "strength": 1, "exp_seed": 2, "exp_strength": 1})
        identity = gnm_body.compose_identity(self.model, 4, 1.0, {}, {})
        expression = gnm_hda.expression_from_seed(self.model, 2, 1.0)
        expected = self.model(identity=identity, expression=expression)
        np.testing.assert_allclose(self.positions(), expected, atol=1e-5)

    def test_random_bodies_have_human_proportions(self):
        for seed in range(20):
            joints = self.joints(seed=seed, strength=1.0)
            left = np.linalg.norm(joints["left_knee"] - joints["left_leg"])
            right = np.linalg.norm(joints["right_knee"] - joints["right_leg"])
            self.assertAlmostEqual(left, right, delta=0.01)
            self.assertTrue(1.3 < joints["head"][1] < 1.75, joints["head"])

    def test_bone_length_scales_only_its_bone(self):
        before, after = self.joints(), self.joints({"left_knee": 0.1})
        def length(joints, start, end):
            return np.linalg.norm(joints[end] - joints[start])
        self.assertAlmostEqual(
            length(after, "left_leg", "left_knee") / length(before, "left_leg", "left_knee"),
            1.1, places=4)
        for start, end in (("right_leg", "right_knee"), ("left_knee", "left_foot"),
                           ("left_arm", "left_elbow")):
            self.assertAlmostEqual(
                length(after, start, end), length(before, start, end), places=5)

    def test_every_control_moves_the_mesh(self):
        for base in gnm_body.IDENTITY_MULTIPARM_GROUPS.values():
            with self.subTest(base):
                self.node.parm(base + "_components").set(1)
                self.node.parm(base + "_val0").set(2)
                self.assertGreater(np.abs(self.positions() - self.template).max(), 1e-4)
                self.node.parm(base + "_components").set(0)
        parms = ["bone_" + name for name in gnm_body.bone_names(self.model)]
        for parm in parms + ["eyes_val0", "eyes_val1", "eyes_val2", "iris_val"]:
            with self.subTest(parm):
                self.node.parm(parm).set(0.3)
                # Eyeball 2 moves the eyes by micrometres, on the head model too.
                self.assertGreater(np.abs(self.positions() - self.template).max(), 1e-6)
                self.node.parm(parm).set(0)

    def test_semantic_expression_moves_only_the_head(self):
        self.node.parm("semantic_expression_strength").set(1)
        moved = np.linalg.norm(self.positions() - self.template, axis=1) > 1e-5
        self.assertTrue(moved.any())
        self.assertFalse((moved & ~self.model.vertex_group_mask("head")).any())

    def test_expression_basis_matches_the_head_model(self):
        # Expression seeds, sliders, and labels must mean the same on both nodes.
        head = gnm_hda.get_model()
        self.assertEqual(list(self.model.expression_names), list(head.expression_names))
        norms = [np.sort(np.linalg.norm(np.asarray(m.expression_basis), axis=2).max(1))
                 for m in (self.model, head)]
        np.testing.assert_allclose(*norms, atol=1e-6)

    def test_point_groups_match_the_model(self):
        groups = {g.name(): g for g in self.node.geometry().pointGroups()}
        self.assertEqual(len(groups), 50)
        for name in ("head", "left_hand", "tongue", "left_eye"):
            np.testing.assert_array_equal(
                [p.number() for p in groups[name].points()],
                np.flatnonzero(self.model.vertex_group_mask(name)))

    def test_polygons_face_outward(self):
        # A closed mesh with outward faces has a positive signed volume.
        # Houdini's front faces are clockwise, hence the sign.
        quads = np.array([[v.point().number() for v in prim.vertices()]
                          for prim in self.node.geometry().prims()])
        a, b, c, d = (self.positions()[quads[:, i]] for i in range(4))
        volume = sum(np.einsum("ij,ij->i", p, np.cross(q, r)).sum()
                     for p, q, r in ((a, b, c), (a, c, d))) / 6
        self.assertLess(volume, -0.03)

    def connect_head(self, **parms):
        hou.hda.installFile("houdini/otls/gnm.gnm_head.1.0.hda")
        head = self.geo_node.createNode("gnm::gnm_head::1.0")
        head.setParms({"strength": 0, **parms})
        self.node.setInput(0, head)
        return head

    def test_the_face_moves_exactly_like_the_connected_head(self):
        head = self.connect_head()
        def head_positions():
            return np.array(head.geometry().pointFloatAttribValues("P")).reshape(-1, 3)
        neutral = head_positions()
        np.testing.assert_array_equal(self.positions(), self.template)
        for parms in ({"exp_seed": 3, "exp_strength": 1},
                      {"exp_strength": 0, "shape_jaw_drop": 1, "shape_tongue_out": 0.5},
                      {"exp_strength": 1, "iris_val": 1}):
            with self.subTest(parms):
                head.setParms(parms)
                expected = self.template.copy()
                expected[gnm_body.head_points()] += head_positions() - neutral
                self.assertGreater(np.abs(expected - self.template).max(), 0.005)
                np.testing.assert_allclose(self.positions(), expected, atol=1e-6)

    def test_only_the_expression_of_the_head_carries_over(self):
        self.connect_head(seed=5, strength=1, head_rotx=30, translationy=1)
        np.testing.assert_array_equal(self.positions(), self.template)
        np.testing.assert_array_equal(
            [p.position() for p in self.node.geometry(1).points()],
            [list(self.joints()[name]) for name in self.model.joint_names])

    def test_the_head_replaces_the_random_expression_and_the_sliders_add(self):
        self.connect_head(exp_seed=3, exp_strength=1)
        self.node.setParms({"exp_seed": 8, "exp_strength": 1, "iris_val": 2})
        expression = gnm_hda.compose_expression(self.model, 3, 1.0, {"pupils": {0: 2.0}})
        np.testing.assert_allclose(
            self.positions(), self.model(expression=expression.astype(np.float32)), atol=1e-6)

    def skeleton(self, output):
        geo = self.node.geometry(output)
        self.assertEqual(geo.pointStringAttribValues("name"), tuple(self.model.joint_names))
        return (np.reshape(geo.pointFloatAttribValues("P"), (-1, 3)),
                np.reshape(geo.pointFloatAttribValues("transform"), (-1, 3, 3)))

    def test_the_posed_body_turns_like_the_connected_head(self):
        hou.hda.installFile("houdini/otls/gnm.gnm_body_deform.1.0.hda")
        deform = self.geo_node.createNode("gnm::gnm_body_deform::1.0")
        for i in range(3):
            deform.setInput(i, self.node, i)
        head = self.connect_head()
        self.node.parm("head_rotation").set(1)
        parts = {name: np.asarray(gnm_hda.get_model().vertex_group(name)) == 1
                 for name in ("left_eye", "right_eye")}
        def posed(node, points=slice(None)):
            return np.reshape(node.geometry().pointFloatAttribValues("P"), (-1, 3))[points]
        def turn(before, after):  # the rotation that best fits the points
            u, _, vt = np.linalg.svd((after - after.mean(0)).T @ (before - before.mean(0)))
            return u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
        head_rest, body_rest = posed(head), posed(deform, gnm_body.head_points())
        np.testing.assert_allclose(posed(deform), self.positions(), atol=1e-5)
        head.setParms({"neck_roty": 40, "head_rotx": 20, "head_rotz": -15,
                       "lefteye_roty": 25, "righteye_rotx": -10})
        head_posed, body_posed = posed(head), posed(deform, gnm_body.head_points())
        for name, part in parts.items():
            with self.subTest(name):
                expected = turn(head_rest[part], head_posed[part])
                self.assertGreater(np.abs(expected - np.eye(3)).max(), 0.3)
                np.testing.assert_allclose(
                    turn(body_rest[part], body_posed[part]), expected, atol=1e-3)

    def test_the_head_turns_only_its_joints_of_the_animated_skeleton(self):
        self.node.setParms({"seed": 4, "strength": 1})
        self.connect_head(seed=5, strength=1, neck_roty=40, translationy=1)
        rest = self.skeleton(1)
        for actual, expected in zip(self.skeleton(2), rest):  # off by default
            np.testing.assert_array_equal(actual, expected)
        self.node.parm("head_rotation").set(1)
        for actual, expected in zip(self.skeleton(1), rest):
            np.testing.assert_array_equal(actual, expected)
        positions, axes = self.skeleton(2)
        turned = [name for name, a, b in zip(self.model.joint_names, axes, rest[1])
                  if np.abs(a - b).max() > 1e-5]
        self.assertEqual(sorted(turned), ["head", "left_eye", "neck", "right_eye"])
        moved = np.abs(positions - rest[0]).max(axis=1) > 1e-5
        self.assertEqual(sorted(np.array(self.model.joint_names)[moved]),
                         ["head", "left_eye", "right_eye"])
        self.node.setInput(0, None)
        for actual, expected in zip(self.skeleton(2), rest):
            np.testing.assert_array_equal(actual, expected)

    def test_the_body_takes_the_shape_of_the_connected_head(self):
        self.node.setParms({"seed": 4, "strength": 1})
        own, rest = self.positions(), self.skeleton(1)
        head = self.connect_head(seed=5, strength=1, exp_seed=3, exp_strength=1,
                                 shape_jaw_drop=0.5)
        self.node.parm("head_expression").set(0)
        np.testing.assert_array_equal(self.positions(), own)  # off by default
        self.node.setParms({"head_expression": 1, "head_shape": 1})
        shaped = self.positions()
        shape = np.reshape(head.geometry().pointFloatAttribValues("P"), (-1, 3))
        points, neck = gnm_body.head_points(), gnm_body.neck_positions()
        above = neck == 1
        offsets = shaped[points] - shape
        shift = offsets[above].mean(axis=0)
        np.testing.assert_allclose(offsets[above], np.tile(shift, (above.sum(), 1)), atol=1e-5)
        others = np.ones(len(shaped), dtype=bool)
        others[points[neck > 0]] = False
        np.testing.assert_allclose(shaped[others], own[others], atol=1e-5)
        self.assertLess(abs(shaped[:, 1].max() - own[:, 1].max()), 0.02)

        joints = gnm_hda.get_model().joint_positions_bind_pose(
            gnm_hda.identity_from_seed(gnm_hda.get_model(), 5, 1.0))
        positions, axes = self.skeleton(1)
        np.testing.assert_array_equal(axes, rest[1])
        for i, name in enumerate(self.model.joint_names):
            expected = rest[0][i]
            if name in ("left_eye", "right_eye"):
                expected = joints[gnm_hda.get_model().joint_names.index(name)] + shift
            np.testing.assert_allclose(positions[i], expected, atol=1e-5, err_msg=name)
        np.testing.assert_array_equal(self.skeleton(2)[0], positions)

    def test_the_neck_blend_shapes_only_the_neck(self):
        head = self.connect_head(seed=5, strength=1)
        own = self.positions()
        self.node.parm("head_shape").set(1)
        smooth = self.positions()
        shape = np.reshape(head.geometry().pointFloatAttribValues("P"), (-1, 3))
        points, neck = gnm_body.head_points(), gnm_body.neck_positions()
        shift = (smooth[points] - shape)[neck == 1].mean(axis=0)
        for value, expected in ((0, own[points]), (1, shape + shift)):
            with self.subTest(value):
                self.node.parm("neck_blend").set(
                    hou.Ramp((hou.rampBasis.Linear,) * 2, (0, 1), (value, value)))
                changed = self.positions()
                np.testing.assert_allclose(
                    changed[points[neck < 1]], expected[neck < 1], atol=1e-5)
                others = np.setdiff1d(np.arange(len(own)), points[neck < 1])
                np.testing.assert_array_equal(changed[others], smooth[others])

    def test_with_the_option_off_the_head_does_nothing(self):
        self.node.setParms({"exp_seed": 8, "exp_strength": 1})
        alone = self.positions()
        self.connect_head(exp_seed=3, exp_strength=1, shape_jaw_drop=1)
        self.assertGreater(np.abs(self.positions() - alone).max(), 0.005)
        self.node.parm("head_expression").set(0)
        np.testing.assert_array_equal(self.positions(), alone)

    def test_a_step_in_the_neck_blend_stays_a_step(self):
        self.node.setParms({"seed": 4, "strength": 1})
        head = self.connect_head(seed=5, strength=1)
        own = self.positions()
        self.node.parm("head_shape").set(1)
        shape = np.reshape(head.geometry().pointFloatAttribValues("P"), (-1, 3))
        points, neck = gnm_body.head_points(), gnm_body.neck_positions()
        shift = (self.positions()[points] - shape)[neck == 1].mean(axis=0)
        self.node.parm("neck_blend").set(hou.Ramp(
            (hou.rampBasis.Constant,) * 3, (0, 0.5, 1), (0, 1, 1)))
        expected = np.where(neck[:, None] < 0.5, own[points], shape + shift)
        np.testing.assert_allclose(self.positions()[points], expected, atol=1e-5)

    def test_a_head_with_values_that_are_not_finite_is_explained(self):
        head = self.connect_head()
        self.node.setParms({"head_rotation": 1, "head_shape": 1})
        for name, build in ((gnm_hda.EXPRESSION_ATTRIB, gnm_body.build_geometry),
                            (gnm_hda.FACE_SHAPES_ATTRIB, gnm_body.build_geometry),
                            (gnm_hda.IDENTITY_ATTRIB, gnm_body.build_skeleton),
                            (gnm_hda.ROTATIONS_ATTRIB, gnm_body.build_animated_skeleton)):
            with self.subTest(name):
                broken = hou.Geometry(head.geometry())
                values = list(broken.attribValue(name))
                broken.setGlobalAttribValue(name, [float("nan")] + values[1:])
                with self.assertRaisesRegex(ValueError, f"{name} .*not finite"):
                    build(hou.Geometry(), self.node, broken)

    def test_an_input_that_is_not_a_head_is_explained(self):
        self.node.setInput(0, self.geo_node.createNode("box"))
        with self.assertRaises(hou.OperationFailed):
            self.node.cook(force=True)
        self.assertIn("Connect a GNM Head", str(
            [error for child in self.node.children() for error in child.errors()]))

    def test_skeleton_joints_follow_the_identity(self):
        self.node.setParms({"seed": 4, "strength": 1, "bone_left_knee": 0.2})
        geo = self.node.geometry(1)
        self.assertEqual(geo.pointStringAttribValues("name"), tuple(self.model.joint_names))
        expected = self.joints({"left_knee": 0.2}, seed=4, strength=1.0)
        for point in geo.points():
            np.testing.assert_allclose(
                point.position(), expected[point.attribValue("name")], atol=1e-5)
        bones = {tuple(v.point().attribValue("name") for v in prim.vertices())
                 for prim in geo.prims()}
        self.assertEqual(len(bones), 63)
        self.assertIn(("left_leg", "left_knee"), bones)

    def test_rig_pose_turns_joints_as_gnm_does(self):
        # One axis per joint, so that Euler angles and GNM's axis-angle agree.
        turns = {"hips": (0, 25, 0), "spine_2": (15, 0, 0), "right_arm": (0, 0, 40),
                 "left_elbow": (0, -50, 0), "left_knee": (0, 60, 0),
                 "left_hand_index_2": (30, 0, 0)}
        self.node.setParms({"seed": 4, "strength": 1})
        pose = self.geo_node.createNode("kinefx::rigpose")
        pose.setInput(0, self.node, 1)
        pose.parm("transformations").set(len(turns))
        rotations = np.zeros((self.model.num_joints, 3), dtype=np.float32)
        for i, (name, turn) in enumerate(turns.items()):
            pose.parm(f"group{i}").set("@name=" + name)
            pose.parmTuple(f"r{i}").set(turn)
            rotations[self.model.joint_names.index(name)] = np.deg2rad(turn)
        identity = gnm_body.compose_identity(self.model, 4, 1.0, {}, {})
        expected = np.asarray(self.model.get_posed_joint_transforms(
            identity.astype(np.float32), rotations, np.zeros(3, dtype=np.float32)))
        geo = pose.geometry()
        self.assertEqual(geo.pointStringAttribValues("name"), tuple(self.model.joint_names))
        np.testing.assert_allclose(
            np.reshape(geo.pointFloatAttribValues("P"), (-1, 3)), expected[:, :3, 3], atol=1e-4)
        np.testing.assert_allclose(
            np.reshape(geo.pointFloatAttribValues("transform"), (-1, 3, 3)),
            expected[:, :3, :3].transpose(0, 2, 1), atol=1e-4)

    def test_too_many_components_warn(self):
        self.node.parm("hand_components").set(9)
        self.node.cook(force=True)
        warnings = [w for n in self.node.allSubChildren() for w in n.warnings()]
        self.assertTrue(any("model has only 8" in w for w in warnings), warnings)

    def test_an_old_gnm_clone_gets_a_clear_error(self):
        gnm_body.get_model.cache_clear()
        self.addCleanup(gnm_body.get_model)
        with mock.patch.object(gnm_body.gnm_numpy, "GNMVariant", object()):
            with self.assertRaisesRegex(RuntimeError, "Update the clone"):
                gnm_body.get_model()

    def test_the_module_imports_from_a_clone_without_the_deformation_rig(self):
        # Such a clone must get as far as get_model, which says to update it.
        import gnm.shape
        import gnm.shape.gnm_deformation_rig as rig
        self.addCleanup(setattr, gnm.shape, "gnm_deformation_rig", rig)
        del gnm.shape.gnm_deformation_rig
        spec = importlib.util.spec_from_file_location("gnm_body_old_clone", gnm_body.__file__)
        with mock.patch.dict("sys.modules", {"gnm.shape.gnm_deformation_rig": None}):
            spec.loader.exec_module(importlib.util.module_from_spec(spec))


if __name__ == "__main__":
    unittest.main()

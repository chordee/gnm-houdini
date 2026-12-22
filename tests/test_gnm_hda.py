import json
import os
import tempfile
import unittest

import hou
import numpy as np

import gnm_hda


class FakeNode:
    """Duck-types the two hou.Node methods read_params uses.

    Faithful to real hou.Node: evalParm/evalParmTuple raise on parm names
    that don't exist on the node. Callers only need to override the parms
    a given test cares about; everything read_params always reads has a
    default here so unrelated tests don't have to spell it out.
    """

    _DEFAULTS = {
        "seed": 0, "strength": 1.0, "exp_seed": 0, "exp_strength": 0.0,
        "head_components": 0, "teeth_components": 0,
        "lefteye_components": 0, "righteye_components": 0,
        "lowerface_components": 0, "tongue_components": 0,
        "eyes_val0": 0.0, "eyes_val1": 0.0, "eyes_val2": 0.0,
        "iris_val": 0.0,
        "neck_rot": (0.0, 0.0, 0.0), "head_rot": (0.0, 0.0, 0.0),
        "lefteye_rot": (0.0, 0.0, 0.0), "righteye_rot": (0.0, 0.0, 0.0),
        "translation": (0.0, 0.0, 0.0),
        "semantic_gender": 0, "semantic_ethnicity": 0, "semantic_seed": 0,
        "semantic_strength": 0.0,
        "semantic_expression_label": 0, "semantic_expression_seed": 0,
        "semantic_expression_strength": 0.0,
        "gnm_file": "", "gnm_file_start": 1.0,
        "gnm_file_exp_strength": 1.0, "gnm_file_smooth": 0,
        "openxr_file": "", "openxr_file_start": 1.0,
        **{f"shape_{name}": 0.0
           for names in gnm_hda.FACE_SHAPES.values() for name in names},
    }

    def __init__(self, parms=None):
        self._parms = dict(self._DEFAULTS)
        self._parms.update(parms or {})

    def evalParm(self, name):
        if name not in self._parms:
            raise KeyError(name)
        return self._parms[name]

    def evalParmTuple(self, name):
        if name not in self._parms:
            raise KeyError(name)
        return self._parms[name]


class GnmHdaTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.model = gnm_hda.get_model()

    def test_identity_from_seed_is_deterministic(self):
        a = gnm_hda.identity_from_seed(self.model, 7, 1.0)
        b = gnm_hda.identity_from_seed(self.model, 7, 1.0)
        np.testing.assert_array_equal(a, b)

    def test_different_seed_gives_different_identity(self):
        a = gnm_hda.identity_from_seed(self.model, 7, 1.0)
        b = gnm_hda.identity_from_seed(self.model, 8, 1.0)
        self.assertGreater(np.abs(a - b).max(), 0.0)

    def test_identity_shape(self):
        a = gnm_hda.identity_from_seed(self.model, 0, 1.0)
        self.assertEqual(a.shape, (self.model.identity_dim,))

    def test_strength_zero_gives_zero_identity(self):
        a = gnm_hda.identity_from_seed(self.model, 42, 0.0)
        np.testing.assert_array_equal(a, np.zeros(self.model.identity_dim))

    def test_negative_seeds_are_valid_and_distinct(self):
        for from_seed in (gnm_hda.identity_from_seed, gnm_hda.expression_from_seed):
            a, b, positive = (from_seed(self.model, seed, 1.0) for seed in (-1, -2, 1))
            self.assertGreater(np.abs(a - b).max(), 0.0)
            self.assertGreater(np.abs(a - positive).max(), 0.0)
            np.testing.assert_array_equal(a, from_seed(self.model, -1, 1.0))

    def test_generate_returns_mesh_shape(self):
        identity = gnm_hda.identity_from_seed(self.model, 3, 1.0)
        verts = gnm_hda.generate(self.model, identity)
        self.assertEqual(np.asarray(verts).shape, (17821, 3))

    def test_generate_zero_identity_is_template(self):
        zero = np.zeros(self.model.identity_dim)
        verts = np.asarray(gnm_hda.generate(self.model, zero))
        template = np.asarray(self.model.template_vertex_positions)
        self.assertTrue(np.allclose(verts, template, atol=1e-5))

    def test_build_geometry_uvs_stay_on_their_points(self):
        import hou
        geo = hou.Geometry()
        gnm_hda.build_geometry(geo, FakeNode({"strength": 0.0}))
        prims = geo.prims()
        quads = np.asarray(self.model.quads)
        quad_uvs = np.asarray(self.model.quad_uvs_udim, dtype=float)
        for i in (0, 1, len(prims) - 1):
            expected = dict(zip(quads[i].tolist(), quad_uvs[i].tolist()))
            actual = {vtx.point().number(): vtx.attribValue("uv")
                      for vtx in prims[i].vertices()}
            self.assertEqual(actual.keys(), expected.keys())
            for point, (u, v, w) in actual.items():
                np.testing.assert_allclose((u, v), expected[point], atol=1e-6)
                self.assertEqual(w, 0.0)

    def test_build_geometry_puts_each_part_in_its_own_udim_tile(self):
        import hou
        geo = hou.Geometry()
        gnm_hda.build_geometry(geo, FakeNode({"strength": 0.0}))
        uvs = np.array(geo.vertexFloatAttribValues("uv")).reshape(-1, 4, 3)
        tiles = 1001 + np.floor(uvs[:, :, 0]).astype(int)
        points = np.array([[v.point().number() for v in prim.vertices()]
                           for prim in geo.prims()])
        self.assertEqual(set(uvs[:, :, 1].astype(int).ravel()), {0})
        for groups, expected in (
            (("skin",), {1001}),
            (("left_eye",), {1002, 1003}),
            (("right_eye",), {1004, 1005}),
            (("upper_teeth_and_gums", "lower_teeth_and_gums"), {1006}),
            (("tongue",), {1007}),
        ):
            in_part = self.model.vertex_group_mask(*groups)[points].all(axis=1)
            self.assertEqual(set(tiles[in_part].ravel()), expected, groups)

    def test_build_geometry_normals_point_outward(self):
        import hou
        geo = hou.Geometry()
        gnm_hda.build_geometry(geo, FakeNode({"strength": 0.0}))
        points = geo.points()
        pos = np.array([p.position() for p in points])
        for axis, name in ((2, "nose tip"), (1, "crown")):
            point = points[int(pos[:, axis].argmax())]
            for prim in point.prims():
                self.assertGreater(prim.normal()[axis], 0.0, name)

    def test_add_uv_attribute_rejects_mismatched_quad_count(self):
        import hou

        class FakeModel:
            quads = np.zeros((3, 4), dtype=int)
            quad_uvs_udim = np.zeros((2, 4, 2), dtype=float)

        geo = hou.Geometry()
        geo.createPoints([(0.0, 0.0, 0.0)] * 3)
        with self.assertRaises(ValueError):
            gnm_hda.add_uv_attribute(geo, FakeModel())

    def test_add_uv_attribute_rejects_wrong_corner_count(self):
        import hou

        class FakeModel:
            quads = np.zeros((3, 4), dtype=int)
            quad_uvs_udim = np.zeros((3, 3, 2), dtype=float)

        geo = hou.Geometry()
        geo.createPoints([(0.0, 0.0, 0.0)] * 3)
        with self.assertRaises(ValueError):
            gnm_hda.add_uv_attribute(geo, FakeModel())

    def test_add_uv_attribute_rejects_wrong_component_count(self):
        import hou

        class FakeModel:
            quads = np.zeros((3, 4), dtype=int)
            quad_uvs_udim = np.zeros((3, 4, 3), dtype=float)

        geo = hou.Geometry()
        geo.createPoints([(0.0, 0.0, 0.0)] * 3)
        with self.assertRaises(ValueError):
            gnm_hda.add_uv_attribute(geo, FakeModel())

    def test_build_geometry_counts(self):
        import hou
        geo = hou.Geometry()
        gnm_hda.build_geometry(geo, FakeNode({"seed": 7, "strength": 1.0}))
        self.assertEqual(len(geo.iterPoints()), 17821)
        self.assertEqual(len(geo.iterPrims()), 17662)
        self.assertEqual({prim.numVertices() for prim in geo.iterPrims()}, {4})

    def test_build_geometry_results_do_not_affect_each_other(self):
        import hou
        first, second, again = hou.Geometry(), hou.Geometry(), hou.Geometry()
        gnm_hda.build_geometry(first, FakeNode({"seed": 1}))
        before = first.pointFloatAttribValues("P")
        gnm_hda.build_geometry(second, FakeNode({"seed": 2}))
        other = second.pointFloatAttribValues("P")
        self.assertEqual(len(other), len(before))
        self.assertNotEqual(other, before)
        second.deletePrims(second.prims()[:100])
        gnm_hda.build_geometry(again, FakeNode({"seed": 1}))
        self.assertEqual(first.pointFloatAttribValues("P"), before)
        self.assertEqual(again.pointFloatAttribValues("P"), before)
        self.assertEqual(len(again.iterPrims()), 17662)

    def test_build_geometry_strength_zero_is_template(self):
        import hou
        geo = hou.Geometry()
        gnm_hda.build_geometry(geo, FakeNode({"seed": 123, "strength": 0.0}))
        pos = np.array([p.position() for p in geo.iterPoints()])
        template = np.asarray(self.model.template_vertex_positions)
        self.assertTrue(np.allclose(pos, template, atol=1e-5))

    def test_build_geometry_has_uv_attribute(self):
        import hou
        geo = hou.Geometry()
        gnm_hda.build_geometry(geo, FakeNode({"seed": 7, "strength": 1.0}))
        self.assertIsNotNone(geo.findVertexAttrib("uv"))
        prim = geo.iterPrims()[0]
        u, v, w = prim.vertices()[0].attribValue("uv")
        quad_uvs = np.asarray(self.model.quad_uvs_udim, dtype=float)
        self.assertAlmostEqual(u, quad_uvs[0, 0, 0], places=6)
        self.assertAlmostEqual(v, quad_uvs[0, 0, 1], places=6)
        self.assertEqual(w, 0.0)

    def test_read_params_multiparm_enable_and_clamp(self):
        node = FakeNode({
            "seed": 1, "strength": 1.0, "exp_seed": 2, "exp_strength": 0.5,
            "head_components": 3,
            "head_enable0": 1, "head_val0": 0.25,
            "head_enable1": 0, "head_val1": 9.0,   # disabled -> dropped
            "head_enable2": 1, "head_val2": 0.0,   # zero -> dropped
            "tongue_components": 999,               # clamped to group size
            **{f"tongue_enable{i}": 0 for i in range(32)},
            "tongue_enable31": 1, "tongue_val31": -1.0,
            "eyes_val1": 0.75,
            "iris_val": 0.5,
        })
        params = gnm_hda.read_params(self.model, node)
        self.assertEqual(params["identity_offsets"],
                         {"head": {0: 0.25}, "eyes": {1: 0.75}})
        self.assertEqual(params["expression_offsets"],
                         {"tongue": {31: -1.0}, "pupils": {0: 0.5}})
        self.assertEqual(params["seed"], 1)
        self.assertEqual(params["exp_strength"], 0.5)
        self.assertEqual(params["warnings"], [
            "tongue_components is 999, but the model has only 32. Entries 32 and up do nothing."])

    def test_build_geometry_returns_warnings_outside_a_cook(self):
        import hou
        warnings = gnm_hda.build_geometry(hou.Geometry(), FakeNode({
            "strength": 0.0, "tongue_components": 999,
            **{f"tongue_enable{i}": 0 for i in range(32)}}))
        self.assertEqual(warnings, [
            "tongue_components is 999, but the model has only 32. Entries 32 and up do nothing."])

    def test_the_hda_shows_build_geometry_warnings_on_the_node(self):
        hda = os.path.join(os.path.dirname(__file__), "..", "houdini", "otls", "gnm.gnm_head.1.0.hda")
        hou.hda.installFile(hda)
        geo = hou.node("/obj").createNode("geo")
        self.addCleanup(geo.destroy)
        head = geo.createNode("gnm::gnm_head::1.0")
        head.parm("tongue_components").set(33)
        head.cook(force=True)
        warnings = [w for n in [head, *head.allSubChildren()] for w in n.warnings()]
        self.assertTrue(any("tongue_components is 33" in w for w in warnings), warnings)

    def test_read_params_pose_degrees_to_radians(self):
        node = FakeNode({
            "head_rot": (0.0, 180.0, 0.0),
            "translation": (0.1, 0.2, 0.3),
        })
        params = gnm_hda.read_params(self.model, node)
        head_row = list(self.model.joint_names).index("head")
        np.testing.assert_allclose(params["rotations"][head_row], [0.0, np.pi, 0.0])
        np.testing.assert_array_equal(
            params["rotations"][[i for i in range(self.model.num_joints) if i != head_row]],
            0.0)
        np.testing.assert_allclose(params["translation"], [0.1, 0.2, 0.3])

    def _positions(self, **parms):
        import hou
        geo = hou.Geometry()
        gnm_hda.build_geometry(geo, FakeNode({"strength": 0.0, **parms}))
        return np.array(geo.pointFloatAttribValues("P"))

    def test_semantic_identity_follows_its_parms(self):
        neutral = self._positions()
        base = {"semantic_strength": 1.0, "semantic_seed": 7}
        sampled = self._positions(**base)
        self.assertGreater(np.abs(sampled - neutral).max(), 1e-4)
        np.testing.assert_array_equal(sampled, self._positions(**base))
        for change in ({"semantic_gender": 1}, {"semantic_ethnicity": 2},
                       {"semantic_seed": 8}, {"semantic_seed": -7}):
            changed = self._positions(**{**base, **change})
            self.assertGreater(np.abs(changed - sampled).max(), 1e-4, change)

    def test_semantic_expression_follows_its_parms(self):
        neutral = self._positions()
        base = {"semantic_expression_strength": 1.0, "semantic_expression_seed": 3}
        sampled = self._positions(**base)
        self.assertGreater(np.abs(sampled - neutral).max(), 1e-4)
        np.testing.assert_array_equal(sampled, self._positions(**base))
        for change in ({"semantic_expression_label": 5},
                       {"semantic_expression_seed": 4}, {"semantic_expression_seed": -3}):
            changed = self._positions(**{**base, **change})
            self.assertGreater(np.abs(changed - sampled).max(), 1e-4, change)

    def test_semantic_parms_do_nothing_at_zero_strength(self):
        np.testing.assert_array_equal(self._positions(), self._positions(
            semantic_gender=1, semantic_seed=9,
            semantic_expression_label=5, semantic_expression_seed=9))

    def _openxr_model(self):
        return gnm_hda.gnm_numpy.GNM.from_remote(
            version=gnm_hda.gnm_numpy.GNMMajorVersion.V4,
            variant=gnm_hda.gnm_numpy.GNMVariant.OPENXR_HEAD)

    def test_models_are_v4(self):
        for model in (self.model, gnm_hda.load_model(gnm_hda.gnm_numpy.GNMVariant.OPENXR_HEAD)):
            self.assertEqual(model.version, "4.0")

    def test_pose_rotates_about_world_axes(self):
        # GNM can read rotations in per-bone frames. That would change what
        # the Pose parameters mean.
        from gnm.shape import gnm_common
        degrees = (20.0, 40.0, -10.0)
        head = list(self.model.joint_names).index("head")
        on_head = np.asarray(self.model.skinning_weights)[head] > 0.999
        pivot = np.asarray(self.model.joint_positions_bind_pose(
            np.zeros(self.model.identity_dim, dtype=np.float32)))[head]
        rest = self._positions().reshape(-1, 3)[on_head]
        posed = self._positions(head_rot=degrees).reshape(-1, 3)[on_head]
        matrix = np.asarray(gnm_common.axis_angle_to_rotation_matrix(np.deg2rad(degrees)))
        np.testing.assert_allclose(posed, (rest - pivot) @ matrix.T + pivot, atol=1e-3)

    def test_face_shapes_cover_every_openxr_expression_once(self):
        names = [name for names in gnm_hda.FACE_SHAPES.values() for name in names]
        self.assertCountEqual(names, self._openxr_model().expression_names)

    def test_face_shapes_match_openxr_model(self):
        openxr = self._openxr_model()
        weights = {"jaw_drop": 0.7, "lip_corner_puller_l": 1.0,
                   "tongue_out": 0.5, "eyes_closed_r": 1.2}
        expression = np.zeros(openxr.expression_dim)
        for name, weight in weights.items():
            expression[list(openxr.expression_names).index(name)] = weight
        identity = np.zeros(openxr.identity_dim)
        identity[3] = 1.5
        rotations = np.zeros((openxr.num_joints, 3))
        rotations[list(openxr.joint_names).index("head")] = np.deg2rad([10.0, 30.0, 0.0])
        rotations[list(openxr.joint_names).index("neck")] = np.deg2rad([0.0, 0.0, 20.0])
        expected = openxr(identity, expression, rotations, np.array([0.1, 0.0, 0.0]))
        actual = self._positions(
            head_components=4, head_val3=1.5,
            **{f"head_enable{i}": int(i == 3) for i in range(4)},
            head_rot=(10.0, 30.0, 0.0), neck_rot=(0.0, 0.0, 20.0),
            translation=(0.1, 0.0, 0.0),
            **{f"shape_{name}": weight for name, weight in weights.items()})
        np.testing.assert_allclose(actual.reshape(-1, 3), expected, atol=1e-6)

    def test_generate_with_face_shapes_accepts_omitted_parameters(self):
        openxr = self._openxr_model()
        expression = np.zeros(openxr.expression_dim)
        expression[list(openxr.expression_names).index("jaw_drop")] = 0.5
        actual = gnm_hda.generate(
            self.model, np.zeros(self.model.identity_dim), face_shapes={"jaw_drop": 0.5})
        np.testing.assert_allclose(actual, openxr(expression=expression), atol=1e-6)

    def test_face_shapes_add_to_other_expressions(self):
        smile = {"semantic_expression_strength": 1.0, "semantic_expression_label": 5}
        jaw = {"shape_jaw_drop": 0.5}
        np.testing.assert_allclose(
            self._positions(**smile, **jaw) - self._positions(**smile),
            self._positions(**jaw) - self._positions(), atol=1e-6)

    def test_second_model_is_needed_only_when_a_shape_is_used(self):
        import unittest.mock as mock
        gnm_hda.face_shape_basis.cache_clear()
        self.addCleanup(gnm_hda.face_shape_basis.cache_clear)
        with mock.patch.object(gnm_hda.gnm_numpy.GNM, "from_remote",
                               side_effect=FileNotFoundError("no network")):
            self._positions()
            with self.assertRaisesRegex(RuntimeError, "README"):
                self._positions(shape_jaw_drop=0.5)

    def test_group_slices_synthetic(self):
        names = ["a_000", "a_001", "b_000", "ccc_000", "ccc_001", "ccc_002"]
        self.assertEqual(
            gnm_hda.group_slices(names),
            {"a": slice(0, 2), "b": slice(2, 3), "ccc": slice(3, 6)},
        )

    def test_group_slices_identity_matches_model(self):
        slices = gnm_hda.group_slices(self.model.identity_names)
        self.assertEqual(
            slices,
            {"head": slice(0, 170), "eyes": slice(170, 173), "teeth": slice(173, 253)},
        )

    def test_group_slices_expression_covers_all_dims(self):
        slices = gnm_hda.group_slices(self.model.expression_names)
        sizes = {k: s.stop - s.start for k, s in slices.items()}
        self.assertEqual(
            sizes,
            {"left_eye_region": 100, "right_eye_region": 100,
             "lower_face_region": 150, "tongue": 32, "pupils": 1},
        )
        spans = sorted((s.start, s.stop) for s in slices.values())
        self.assertEqual(spans[0][0], 0)
        self.assertEqual(spans[-1][1], self.model.expression_dim)
        for (_, stop), (start, _) in zip(spans, spans[1:]):
            self.assertEqual(stop, start)

    def test_expression_from_seed_strength_zero_is_neutral(self):
        e = gnm_hda.expression_from_seed(self.model, 5, 0.0)
        np.testing.assert_array_equal(e, np.zeros(self.model.expression_dim))

    def test_apply_offsets_adds_at_global_indices(self):
        base = np.zeros(6)
        slices = {"a": slice(0, 2), "b": slice(2, 6)}
        out = gnm_hda.apply_offsets(base, slices, {"a": {1: 0.5}, "b": {0: -1.0, 3: 2.0}})
        np.testing.assert_array_equal(out, [0.0, 0.5, -1.0, 0.0, 0.0, 2.0])

    def test_apply_offsets_ignores_out_of_range_and_unknown(self):
        base = np.zeros(3)
        slices = {"a": slice(0, 3)}
        out = gnm_hda.apply_offsets(base, slices, {"a": {5: 9.0}, "nope": {0: 9.0}})
        np.testing.assert_array_equal(out, base)
        self.assertIsNot(out, base)

    def test_compose_identity_offsets_stack_on_seed_base(self):
        base = gnm_hda.identity_from_seed(self.model, 7, 1.0)
        out = gnm_hda.compose_identity(self.model, 7, 1.0, {"head": {3: 1.5}, "teeth": {0: -2.0}})
        expected = base.copy()
        expected[3] += 1.5
        expected[173] += -2.0
        np.testing.assert_array_equal(out, expected)

    def test_compose_expression_neutral_plus_offset(self):
        out = gnm_hda.compose_expression(self.model, 0, 0.0, {"pupils": {0: 1.0}})
        expected = np.zeros(self.model.expression_dim)
        expected[382] = 1.0
        np.testing.assert_array_equal(out, expected)

    def test_compose_identity_adds_semantic_vector(self):
        base = gnm_hda.identity_from_seed(self.model, 7, 1.0)
        semantic = np.zeros(self.model.identity_dim)
        semantic[10] = 2.0
        out = gnm_hda.compose_identity(
            self.model, 7, 1.0, {}, semantic_vector=semantic, semantic_strength=0.5
        )
        expected = base.copy()
        expected[10] += 1.0  # 0.5 * 2.0
        np.testing.assert_allclose(out, expected)

    def test_compose_identity_semantic_defaults_to_noop(self):
        base = gnm_hda.identity_from_seed(self.model, 7, 1.0)
        out = gnm_hda.compose_identity(self.model, 7, 1.0, {})
        np.testing.assert_array_equal(out, base)

    def test_compose_expression_adds_semantic_vector(self):
        semantic = np.zeros(self.model.expression_dim)
        semantic[20] = 4.0
        out = gnm_hda.compose_expression(
            self.model, 0, 0.0, {}, semantic_vector=semantic, semantic_strength=0.25
        )
        expected = np.zeros(self.model.expression_dim)
        expected[20] = 1.0  # 0.25 * 4.0
        np.testing.assert_allclose(out, expected)

    def test_generate_translation_shifts_mesh(self):
        zero = np.zeros(self.model.identity_dim)
        base = np.asarray(gnm_hda.generate(self.model, zero))
        moved = np.asarray(gnm_hda.generate(
            self.model, zero, translation=np.array([0.1, 0.0, 0.0])))
        np.testing.assert_allclose(moved - base,
                                   np.tile([0.1, 0.0, 0.0], (base.shape[0], 1)),
                                   atol=1e-6)

    def test_generate_head_rotation_changes_mesh(self):
        zero = np.zeros(self.model.identity_dim)
        base = np.asarray(gnm_hda.generate(self.model, zero))
        rot = np.zeros((self.model.num_joints, 3))
        rot[list(self.model.joint_names).index("head")] = [0.0, 0.5, 0.0]
        posed = np.asarray(gnm_hda.generate(self.model, zero, rotations=rot))
        self.assertGreater(np.abs(posed - base).max(), 1e-3)

    def test_generate_full_turn_is_identity_rotation(self):
        # Pins the axis-angle unit as radians: a 2*pi turn returns to rest.
        zero = np.zeros(self.model.identity_dim)
        base = np.asarray(gnm_hda.generate(self.model, zero))
        rot = np.zeros((self.model.num_joints, 3))
        rot[list(self.model.joint_names).index("head")] = [0.0, 2.0 * np.pi, 0.0]
        turned = np.asarray(gnm_hda.generate(self.model, zero, rotations=rot))
        np.testing.assert_allclose(turned, base, atol=1e-4)

    def test_import_error_message_points_to_readme(self):
        import subprocess, sys, os, pathlib
        repo = pathlib.Path(gnm_hda.__file__).resolve().parents[2]
        env = dict(os.environ)
        env["PYTHONPATH"] = str(repo / "houdini" / "python")  # no GNM, no deps
        for var in ("HOUDINI_PACKAGE_DIR", "GNM_HOUDINI", "GNM_REPO"):
            env.pop(var, None)  # keep the package from re-adding GNM paths
        proc = subprocess.run(
            # -S skips site-packages so a GNM install there can't leak in and
            # make the import unexpectedly succeed; PYTHONPATH is still honored.
            [sys.executable, "-S", "-c", "import gnm_hda"],
            capture_output=True, text=True, env=env)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("README", proc.stderr)
        self.assertIn("GNM_REPO", proc.stderr)

    def test_model_load_error_message_points_to_readme(self):
        import unittest.mock as mock
        previous_model = gnm_hda._MODEL
        gnm_hda._MODEL = None
        def boom(*args, **kwargs):
            raise FileNotFoundError("gnm_head.npz missing")
        try:
            with mock.patch.object(
                    gnm_hda.gnm_numpy.GNM, "from_remote", staticmethod(boom)):
                with self.assertRaises(RuntimeError) as ctx:
                    gnm_hda.get_model()
                self.assertIn("README", str(ctx.exception))
        finally:
            gnm_hda._MODEL = previous_model


class FileInputTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.model = gnm_hda.get_model()
        cls.head = list(cls.model.joint_names).index("head")

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.dir = directory.name
        frame, fps = hou.frame(), hou.fps()
        self.addCleanup(hou.setFps, fps)
        self.addCleanup(hou.setFrame, frame)

    def _npz(self, name="params.npz", **arrays):
        path = os.path.join(self.dir, name)
        np.savez(path, **arrays)
        return path

    def _json(self, doc, name="weights.json"):
        path = os.path.join(self.dir, name)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(doc, f)
        return path

    def _positions(self, frame=1.0, **parms):
        hou.setFrame(frame)
        geo = hou.Geometry()
        gnm_hda.build_geometry(geo, FakeNode({"strength": 0.0, **parms}))
        return np.array(geo.pointFloatAttribValues("P")).reshape(-1, 3)

    def _shapes(self, frame, **parms):
        hou.setFrame(frame)
        return gnm_hda.read_params(self.model, FakeNode(parms))["face_shapes"]

    def test_gnm_file_reproduces_model_output(self):
        rng = np.random.default_rng(1)
        identity = rng.normal(size=self.model.identity_dim)
        expression = rng.normal(size=(3, self.model.expression_dim))
        rotations = rng.uniform(-0.4, 0.4, size=(3, self.model.num_joints, 3))
        translation = rng.uniform(-0.1, 0.1, size=(3, 3))
        path = self._npz(identity=identity, expression=expression,
                         rotations=rotations, translation=translation, version="4.0")
        for row in range(3):
            expected = self.model(identity, expression[row], rotations[row], translation[row])
            actual = self._positions(5.0 + row, gnm_file=path, gnm_file_start=5.0)
            np.testing.assert_allclose(actual, expected, atol=1e-5, err_msg=f"row {row}")

    def test_gnm_file_frames_round_to_the_nearest_row_and_clamp(self):
        rows = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.2, 0.0, 0.0]])
        path = self._npz(translation=rows)
        rest = self._positions()
        for frame, row in ((1.0, 0), (5.0, 0), (6.4, 1), (6.6, 2), (100.0, 2)):
            moved = self._positions(frame, gnm_file=path, gnm_file_start=5.0)
            np.testing.assert_allclose(moved - rest, np.tile(rows[row], (len(rest), 1)),
                                       atol=1e-5, err_msg=f"frame {frame}")

    def test_gnm_file_single_rows_apply_to_every_frame(self):
        identity = np.zeros((1, self.model.identity_dim))
        identity[0, 0] = 1.0
        translations = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.2, 0.0, 0.0]])
        path = self._npz(identity=identity, translation=translations)
        for row in range(3):
            expected = self.model(identity[0], translation=translations[row])
            np.testing.assert_allclose(
                self._positions(1.0 + row, gnm_file=path), expected, atol=1e-5)

    def test_gnm_file_values_add_to_the_parameters(self):
        identity = np.zeros(self.model.identity_dim)
        identity[0] = 1.0
        path = self._npz(identity=identity, translation=[0.1, 0.0, 0.0])
        expected = self._positions(
            head_components=2, head_enable0=1, head_enable1=1,
            head_val0=1.0, head_val1=0.5, translation=(0.15, 0.0, 0.0))
        actual = self._positions(
            gnm_file=path, head_components=2, head_enable0=1, head_enable1=1,
            head_val0=0.0, head_val1=0.5, translation=(0.05, 0.0, 0.0))
        np.testing.assert_allclose(actual, expected, atol=1e-5)

    def test_pose_tab_rotates_further_than_the_file_pose(self):
        rotations = np.zeros((self.model.num_joints, 3))
        rotations[self.head] = [0.0, np.pi / 2, 0.0]
        path = self._npz(rotations=rotations)
        quarter_x = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
        quarter_y = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
        expected_rotations = np.zeros((self.model.num_joints, 3))
        expected_rotations[self.head] = gnm_hda.gnm_common.rotation_matrix_to_axis_angles(
            quarter_x @ quarter_y)
        expected = self.model(rotations=expected_rotations)
        actual = self._positions(gnm_file=path, head_rot=(90.0, 0.0, 0.0))
        np.testing.assert_allclose(actual, expected, atol=1e-5)

    def test_gnm_file_without_pose_keeps_the_pose_tab_exact(self):
        path = self._npz(translation=[0.0, 0.0, 0.0])
        np.testing.assert_array_equal(
            self._positions(gnm_file=path, head_rot=(10.0, 20.0, 30.0)),
            self._positions(head_rot=(10.0, 20.0, 30.0)))

    def test_expression_strength_scales_only_the_file_expression(self):
        rng = np.random.default_rng(3)
        expression = rng.normal(size=self.model.expression_dim) * 0.5
        rotations = rng.uniform(-0.4, 0.4, size=(self.model.num_joints, 3))
        translation = [0.0, 0.1, 0.0]
        path = self._npz(expression=expression, rotations=rotations, translation=translation)
        offset = np.zeros(self.model.expression_dim)
        offset[gnm_hda.group_slices(self.model.expression_names)["tongue"].start] = 1.0
        for strength in (0.0, 0.5, 1.5):
            with self.subTest(strength=strength):
                expected = self.model(None, strength * expression + offset, rotations, translation)
                actual = self._positions(
                    gnm_file=path, gnm_file_exp_strength=strength,
                    tongue_components=1, tongue_enable0=1, tongue_val0=1.0)
                np.testing.assert_allclose(actual, expected, atol=1e-5)

    def _frame(self, row, smooth, **arrays):
        return gnm_hda.gnm_file_frame(
            {name: np.float32(array) for name, array in arrays.items()}, 1 + row, 1, smooth)

    def test_smoothing_weights_the_nearest_frames_most(self):
        spike = np.zeros((7, 3))
        spike[3] = 9.0
        rows = [self._frame(row, 2, translation=spike)["translation"][0] for row in range(7)]
        np.testing.assert_allclose(rows, [0, 0, 2, 3, 2, 0, 0], atol=1e-5)
        self.assertEqual(self._frame(3, 0, translation=spike)["translation"][0], 9.0)

    def test_smoothing_keeps_a_steady_motion_to_the_ends_of_the_clip(self):
        steps = np.arange(10)[:, None]
        arrays = {"translation": steps * [0.1, 0.0, -0.2],
                  "expression": steps * np.ones(self.model.expression_dim),
                  "rotations": np.zeros((10, self.model.num_joints, 3))}
        arrays["rotations"][:, self.head, 1] = np.deg2rad(8.0) * np.arange(10)
        for row in range(10):
            smoothed = self._frame(row, 4, **arrays)
            for name, array in arrays.items():
                np.testing.assert_allclose(
                    smoothed[name], array[row], atol=1e-5, err_msg=f"{name} row {row}")

    def test_smoothing_averages_rotations_across_180_degrees(self):
        # 170, 180, and 190 degrees, where 190 is stored as -170.
        rotations = np.zeros((3, self.model.num_joints, 3))
        rotations[:, self.head, 1] = np.deg2rad([170.0, 180.0, -170.0])
        rotations[:, 0, 0] = np.deg2rad([10.0, 40.0, 10.0])
        smoothed = self._frame(1, 1, rotations=rotations)["rotations"]
        self.assertAlmostEqual(np.rad2deg(np.linalg.norm(smoothed[self.head])), 180.0, places=2)
        self.assertAlmostEqual(abs(smoothed[self.head, 1]), np.pi, places=4)
        self.assertAlmostEqual(np.rad2deg(smoothed[0, 0]), 25.0, places=2)

    def test_smoothing_leaves_identity_and_single_rows_alone(self):
        identity = np.random.default_rng(0).normal(size=(5, self.model.identity_dim))
        smoothed = self._frame(2, 2, identity=identity, translation=[[0.1, 0.2, 0.3]])
        np.testing.assert_array_equal(smoothed["identity"], np.float32(identity[2]))
        np.testing.assert_array_equal(smoothed["translation"], np.float32([0.1, 0.2, 0.3]))

    def test_the_node_smooths_the_file(self):
        rows = np.zeros((3, 3))
        rows[1, 0] = 0.1
        path = self._npz(translation=rows)
        moved = self._positions(2.0, gnm_file=path, gnm_file_smooth=1) - self._positions()
        np.testing.assert_allclose(moved, np.tile([0.05, 0.0, 0.0], (len(moved), 1)), atol=1e-5)

    def test_gnm_file_errors(self):
        dims = self.model.identity_dim
        for arrays, message in (
            ({"identities": np.zeros(dims)}, "unknown arrays ['identities']"),
            ({"identity": np.zeros(dims + 1)}, "identity has shape"),
            ({"identity": np.zeros((0, dims))}, "identity has shape"),
            ({"identity": np.zeros((2, dims)), "translation": np.zeros((3, 3))},
             "different frame counts [2, 3]"),
            ({"version": "5.0"}, "not GNM Head v3 or v4"),
            ({"identity": np.full(dims, np.nan)}, "identity has values that are not finite"),
        ):
            path = self._npz(name=f"bad{len(message)}.npz", **arrays)
            with self.assertRaises(ValueError) as caught:
                gnm_hda.load_gnm_file(path)
            self.assertIn(message, str(caught.exception))

    def test_gnm_file_is_reread_when_it_changes(self):
        path = self._npz(translation=[0.1, 0.0, 0.0])
        before = gnm_hda.load_gnm_file(path)["translation"][0, 0]
        self._npz(translation=[0.2, 0.0, 0.0])
        stat = os.stat(path)
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
        after = gnm_hda.load_gnm_file(path)["translation"][0, 0]
        self.assertAlmostEqual(float(before), 0.1, places=6)
        self.assertAlmostEqual(float(after), 0.2, places=6)

    def test_openxr_file_uses_fps_to_place_frames(self):
        hou.setFps(24)
        path = self._json({"fps": 10, "frames": [
            {"weights": {"jaw_drop": 0.2}},
            {"weights": {"jaw_drop": 0.5}},
            {"weights": {"jaw_drop": 0.9}}]})
        for frame, weight in ((1.0, 0.2), (3.0, 0.5), (3.6, 0.5), (6.0, 0.9), (100.0, 0.9)):
            shapes = self._shapes(frame, openxr_file=path)
            self.assertAlmostEqual(shapes["jaw_drop"], weight, places=6, msg=f"frame {frame}")

    def test_openxr_file_times_count_from_the_first_frame(self):
        hou.setFps(24)
        path = self._json({"frames": [
            {"time": 100.0, "weights": {"eyes_closed_l": 1.0}},
            {"time": 100.5, "weights": {"eyes_closed_r": 1.0}}]})
        self.assertEqual(self._shapes(10.0, openxr_file=path, openxr_file_start=10.0),
                         {"eyes_closed_l": 1.0})
        self.assertEqual(self._shapes(22.0, openxr_file=path, openxr_file_start=10.0),
                         {"eyes_closed_r": 1.0})

    def test_openxr_file_adds_to_the_face_shapes(self):
        path = self._json({"fps": 24, "frames": [{"weights": {"jaw_drop": 0.5}}]})
        np.testing.assert_allclose(
            self._positions(openxr_file=path, shape_jaw_drop=0.25),
            self._positions(shape_jaw_drop=0.75), atol=1e-6)

    def test_openxr_file_errors(self):
        for doc, message in (
            ({"fps": 24, "frames": []}, "non-empty frames list"),
            ([], "non-empty frames list"),
            ({"fps": 24, "frames": [1]}, "frame 0 is not an object"),
            ({"frames": [{"weights": {}}]}, "frame 0 has no time"),
            ({"fps": 24, "frames": [{"weights": {"jaw_open": 1.0}}]},
             "unknown weight 'jaw_open'"),
            ({"frames": [{"time": 1.0}, {"time": 1.0}]}, "frame times must increase"),
            ({"frames": [{"time": 0.0}, {"time": float("nan")}, {"time": 1.0}]},
             "frame 1 has a time that is not a finite number"),
            ({"frames": [{"time": "0.5"}]}, "frame 0 has a time that is not a finite number"),
            ({"fps": 24, "frames": [{"weights": None}]},
             "frame 0 has weights that are not an object"),
            ({"fps": 24, "frames": [{"weights": {"jaw_drop": float("inf")}}]},
             "frame 0 has a jaw_drop weight that is not a finite number"),
            ({"fps": 24, "frames": [{"weights": {"jaw_drop": 1e40}}]},
             "frame 0 has a jaw_drop weight that is not a finite number"),
            ({"fps": 24, "frames": [{"weights": {"jaw_drop": "1"}}]},
             "frame 0 has a jaw_drop weight that is not a finite number"),
            ({"fps": 24, "frames": [{"weights": {"jaw_drop": True}}]},
             "frame 0 has a jaw_drop weight that is not a finite number"),
            ({"frames": [{"time": True}]}, "frame 0 has a time that is not a finite number"),
            ({"fps": True, "frames": [{"weights": {}}]}, "fps must be a positive number"),
        ):
            path = self._json(doc, name=f"bad{len(message)}.json")
            with self.assertRaises(ValueError) as caught:
                gnm_hda.load_openxr_file(path)
            self.assertIn(message, str(caught.exception))


if __name__ == "__main__":
    unittest.main()

import unittest

import numpy as np

import gnm_hda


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

    def test_generate_returns_mesh_shape(self):
        identity = gnm_hda.identity_from_seed(self.model, 3, 1.0)
        verts = gnm_hda.generate(self.model, identity)
        self.assertEqual(np.asarray(verts).shape, (17821, 3))

    def test_generate_zero_identity_is_template(self):
        zero = np.zeros(self.model.identity_dim)
        verts = np.asarray(gnm_hda.generate(self.model, zero))
        template = np.asarray(self.model.template_vertex_positions)
        self.assertTrue(np.allclose(verts, template, atol=1e-5))

    def test_build_geometry_counts(self):
        import hou
        geo = hou.Geometry()
        gnm_hda.build_geometry(geo, 7, 1.0)
        self.assertEqual(len(geo.iterPoints()), 17821)
        self.assertEqual(len(geo.iterPrims()), 35324)

    def test_build_geometry_strength_zero_is_template(self):
        import hou
        geo = hou.Geometry()
        gnm_hda.build_geometry(geo, 123, 0.0)
        pos = np.array([p.position() for p in geo.iterPoints()])
        template = np.asarray(self.model.template_vertex_positions)
        self.assertTrue(np.allclose(pos, template, atol=1e-5))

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


if __name__ == "__main__":
    unittest.main()

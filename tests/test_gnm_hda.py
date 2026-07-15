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


if __name__ == "__main__":
    unittest.main()

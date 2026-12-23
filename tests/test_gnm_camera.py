import unittest

import hou
import numpy as np

import gnm_camera


def _ndc_from_houdini(camera, points):
    """Projects world points with VEX toNDC, Houdini's own camera projection."""
    vectors = ", ".join("{%r, %r, %r}" % tuple(map(float, point)) for point in points)
    container = hou.node("/obj").createNode("geo")
    try:
        wrangle = container.createNode("attribwrangle")
        wrangle.parm("class").set("detail")
        wrangle.parm("snippet").set(
            f"vector points[] = array({vectors});\n"
            "foreach (vector p; points)\n"
            f'    setpointattrib(0, "ndc", addpoint(0, p), toNDC("{camera.path()}", p));\n')
        ndc = wrangle.geometry().pointFloatAttribValues("ndc")
    finally:
        container.destroy()
    return np.array(ndc).reshape(-1, 3)[:, :2]


def _ndc_from_opencv(cam, points):
    camera_points = (cam["world_to_camera"] @ np.c_[points, np.ones(len(points))].T)[:3]
    pixels = cam["intrinsics"] @ camera_points
    u, v = pixels[:2] / pixels[2]
    width, height = cam["image_size"]
    return np.c_[u / width, 1.0 - v / height]


class OpenCVCameraTest(unittest.TestCase):

    def setUp(self):
        self.obj = hou.node("/obj")
        self.nodes = []
        frame = hou.frame()
        self.addCleanup(hou.setFrame, frame)
        self.addCleanup(lambda: [node.destroy() for node in reversed(self.nodes)])

    def _node(self, type_name, parent=None, **parms):
        node = self.obj.createNode(type_name)
        self.nodes.append(node)
        if parent is not None:
            node.setFirstInput(parent)
        for name, value in parms.items():
            target = node.parmTuple(name) if isinstance(value, tuple) else node.parm(name)
            target.set(value)
        return node

    def _points_in_view(self, camera, count=40):
        # Points inside the view, built in camera space (Houdini cameras look
        # down -z) and moved to world space with the camera's own transform.
        rng = np.random.default_rng(0)
        depth = rng.uniform(1.0, 6.0, count)
        spread = rng.uniform(-0.3, 0.3, (count, 2)) * depth[:, None]
        local = np.c_[spread, -depth]
        world = np.asarray(camera.worldTransform().asTupleOfTuples())
        return np.c_[local, np.ones(count)] @ world

    def assertMatchesHoudini(self, camera, frame=1.0):
        # Converted before the scene moves to `frame`, so the conversion must
        # read the camera at `frame` rather than at the current time.
        hou.setFrame(1.0)
        cam = gnm_camera.opencv_camera(camera, frame)
        hou.setFrame(frame)
        points = self._points_in_view(camera)[:, :3]
        expected = _ndc_from_houdini(camera, points)
        actual = _ndc_from_opencv(cam, points)
        width, height = cam["image_size"]
        error_pixels = np.abs(actual - expected) * [width, height]
        self.assertLess(error_pixels.max(), 1e-3, f"{camera.path()} at frame {frame}")

    def test_default_camera(self):
        self.assertMatchesHoudini(self._node("cam"))

    def test_moved_and_rotated_camera(self):
        self.assertMatchesHoudini(self._node(
            "cam", t=(0.4, 1.6, 3.0), r=(-12.0, 25.0, 8.0), rOrd=2,
            focal=35.0, aperture=36.0))

    def test_camera_under_a_rotated_and_scaled_parent(self):
        parent = self._node("null", t=(1.0, -2.0, 0.5), r=(0.0, 90.0, 30.0), scale=2.5)
        self.assertMatchesHoudini(self._node("cam", parent, t=(0.2, 0.1, 1.0), r=(5.0, -10.0, 0.0)))

    def test_animated_camera(self):
        camera = self._node("cam")
        for frame, x, ry in ((1, 0.0, 0.0), (24, 1.5, 40.0)):
            for name, value in (("tx", x), ("ry", ry)):
                key = hou.Keyframe()
                key.setFrame(frame)
                key.setValue(value)
                camera.parm(name).setKeyframe(key)
        for frame in (1.0, 9.5, 24.0):
            self.assertMatchesHoudini(camera, frame)

    def test_portrait_resolution_and_pixel_aspect(self):
        self.assertMatchesHoudini(self._node("cam", res=(1080, 1920)))
        self.assertMatchesHoudini(self._node("cam", res=(1440, 1080), aspect=1.333))

    def test_screen_window_offset_and_size(self):
        self.assertMatchesHoudini(self._node(
            "cam", res=(1920, 1080), win=(0.1, -0.07), winsize=(0.8, 1.25)))

    def test_focal_units_do_not_change_the_view(self):
        self.assertMatchesHoudini(self._node("cam", focalunits="m", focal=0.035))

    def test_a_node_that_is_not_a_camera_is_explained(self):
        geo = hou.node("/obj").createNode("geo")
        self.addCleanup(geo.destroy)
        with self.assertRaisesRegex(ValueError, "is not a camera"):
            gnm_camera.opencv_camera(geo, 1)

    def test_reports_image_size(self):
        cam = gnm_camera.opencv_camera(self._node("cam", res=(1920, 1080)), 1.0)
        self.assertEqual(tuple(cam["image_size"]), (1920, 1080))

    def test_camera_under_a_non_uniformly_scaled_parent(self):
        self.assertMatchesHoudini(self._node(
            "cam", self._node("null", s=(1.0, 2.0, 0.5), r=(0.0, 30.0, 0.0)), t=(0.0, 0.0, 2.0)))

    def test_rejects_cameras_it_cannot_convert(self):
        for camera, message in (
            (self._node("cam", projection="ortho"), "perspective"),
            (self._node("cam", self._node("null", s=(-1.0, 1.0, 1.0))), "mirror"),
        ):
            with self.assertRaises(ValueError) as caught:
                gnm_camera.opencv_camera(camera, 1.0)
            self.assertIn(message, str(caught.exception))


if __name__ == "__main__":
    unittest.main()

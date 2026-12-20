"""Checks the fit against GNM Prediction itself. Slow: needs the models and a GPU.

Run from the server environment:
  python -m unittest discover -s server/tests -p test_fit.py
"""

import pathlib
import sys
import unittest

import numpy as np
from gnm.prediction.fitter import sample_data_loader

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import gnm_fit  # noqa: E402


def _rigid(rx, ry, rz, translation):
    """A 4x4 world transform for column vectors, rotations in degrees."""
    x, y, z = np.deg2rad([rx, ry, rz])
    rotate_x = np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
    rotate_y = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    rotate_z = np.array([[np.cos(z), -np.sin(z), 0], [np.sin(z), np.cos(z), 0], [0, 0, 1]])
    transform = np.eye(4)
    transform[:3, :3] = rotate_z @ rotate_y @ rotate_x
    transform[:3, 3] = translation
    return transform


class CameraMotionTest(unittest.TestCase):

    def test_a_small_move_far_from_the_origin_counts(self):
        still = np.repeat(np.eye(4)[None], 2, 0)
        still[:, 0, 3] = 1000.0
        moved = still.copy()
        moved[1, 0, 3] = 1000.005
        self.assertFalse(gnm_fit.camera_moves(still))
        self.assertTrue(gnm_fit.camera_moves(moved))


class FitTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.models = gnm_fit.load_models()
        cls.photo = sample_data_loader.load_sample("single_image/image_01.jpg").images[None]

    def _vertices(self, result, frame=0):
        return np.asarray(self.models.gnm_np(
            result["identity"][0], result["expression"][frame],
            result["rotations"][frame], result["translation"][frame]))

    def _camera(self, frames, transforms=None):
        height, width = frames.shape[1:3]
        intrinsics, world_to_camera = gnm_fit.default_camera(width, height, len(frames))
        intrinsics[:, 0, 0] = intrinsics[:, 1, 1] = 1.2 * max(width, height)
        if transforms is not None:
            # Moving the camera by T moves the world it sees by T as well.
            world_to_camera = world_to_camera @ np.linalg.inv(transforms)
        return intrinsics, world_to_camera

    def _moved(self, transform):
        """Fits through the camera moved by `transform` and compares the head
        with the first fit moved the same way: 3D distances in meters, and
        pixel distances for the half of the head nearer the camera."""
        intrinsics, world_to_camera = self._camera(self.photo, transform[None])
        result, _ = gnm_fit.fit(self.models, self.photo, intrinsics, world_to_camera)
        expected = self.reference @ transform[:3, :3].T + transform[:3, 3]
        actual = self._vertices(result)

        def project(points):
            camera = (world_to_camera[0] @ np.c_[points, np.ones(len(points))].T)[:3]
            pixels = intrinsics[0] @ camera
            return (pixels[:2] / pixels[2]).T, camera[2]

        actual_pixels, depth = project(actual)
        near = depth < np.median(depth)
        pixel_error = np.linalg.norm(actual_pixels - project(expected)[0], axis=1)[near]
        return np.linalg.norm(actual - expected, axis=1), pixel_error

    def test_moving_the_camera_moves_the_head_with_it(self):
        first, _ = gnm_fit.fit(self.models, self.photo, *self._camera(self.photo))
        self.reference = self._vertices(first)

        shifted, _ = self._moved(_rigid(0.0, 0.0, 0.0, [0.5, 1.2, -2.0]))
        self.assertLess(shifted.max(), 0.001, "a moved camera gives the same head, moved")

        # A rotated world changes the optimizer's path. The head then differs
        # by a few millimeters along directions one photo cannot see, mostly
        # depth, but lines up with the photo within a pixel. A coordinate
        # error would be off by centimeters or mirrored.
        turned, pixels = self._moved(_rigid(-10.0, 35.0, 5.0, [0.5, 1.2, -2.0]))
        print(f"\nshifted camera: max {1000 * shifted.max():.2f} mm;"
              f" turned camera: mean {1000 * turned.mean():.2f} mm, 95th percentile"
              f" {np.percentile(pixels, 95):.2f} px")
        self.assertLess(np.percentile(pixels, 95), 1.0)
        self.assertLess(turned.mean(), 0.005)

    def test_a_moving_camera_is_used_frame_by_frame(self):
        frames = sample_data_loader.load_sample("video/set_01/clip_01.mp4", max_frames=6).images
        transforms = np.stack([_rigid(0.0, 3.0 * i, 0.0, [0.03 * i, 0.0, 0.0]) for i in range(6)])
        intrinsics, still = self._camera(frames)
        _, moving = self._camera(frames, transforms)
        reference, _ = gnm_fit.fit(self.models, frames, intrinsics, still)
        result, _ = gnm_fit.fit(self.models, frames, intrinsics, moving)

        def pixels(world_to_camera, points):
            camera = (world_to_camera @ np.c_[points, np.ones(len(points))].T)[:3]
            projected = intrinsics[0] @ camera
            return (projected[:2] / projected[2]).T, camera[2]

        # Each frame of the plate is seen through its own camera, so the head
        # lines up with the plate in every frame. With only the first camera,
        # the last frame is off by about 110 px.
        errors = []
        for frame in range(6):
            expected, depth = pixels(still[frame], self._vertices(reference, frame))
            actual, _ = pixels(moving[frame], self._vertices(result, frame))
            near = depth < np.median(depth)
            errors.append(np.percentile(np.linalg.norm(actual - expected, axis=1)[near], 95))
        print("\nmoving camera, 95th percentile per frame:",
              " ".join(f"{error:.2f}" for error in errors), "px")
        self.assertLess(max(errors), 3.0)

    def test_known_focal_length_stays_fixed(self):
        intrinsics, world_to_camera = self._camera(self.photo)
        _, focal = gnm_fit.fit(self.models, self.photo, intrinsics, world_to_camera)
        np.testing.assert_allclose(focal, [intrinsics[0, 0, 0], intrinsics[0, 1, 1]], rtol=1e-6)

    def test_without_a_camera_the_head_is_upright_in_front_of_the_origin(self):
        result, focal = gnm_fit.fit(self.models, self.photo)
        vertices = self._vertices(result)
        crown = vertices[vertices[:, 1].argmax()]
        chin_side = vertices[vertices[:, 1].argmin()]
        self.assertLess(vertices.mean(0)[2], -0.1, "the head is down -z, in front of the camera")
        self.assertGreater(crown[1] - chin_side[1], 0.2, "the head is upright")
        self.assertEqual(len(focal), 2)
        self.assertGreater(min(focal), 0.0)


if __name__ == "__main__":
    unittest.main()

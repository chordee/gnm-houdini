"""The server's HTTP API in mock mode: no models or GPU needed.

Run from the server environment:
  python -m unittest discover -s server/tests -p test_server.py
"""

import gc
import importlib
import io
import json
import os
import pathlib
import sys
import tempfile
import threading
import time
import unittest
import weakref
from unittest import mock

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))


def _png(width=64, height=48, value=0):
    buffer = io.BytesIO()
    Image.fromarray(np.full((height, width, 3), value, np.uint8)).save(buffer, "PNG")
    return buffer.getvalue()


def _camera(frames, width=64, height=48, focal=80.0):
    intrinsics = [[[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]]] * frames
    world_to_camera = [np.diag([1.0, -1.0, -1.0, 1.0]).tolist()] * frames
    return {"image_size": [width, height], "intrinsics": intrinsics,
            "world_to_camera": world_to_camera}


class ServerTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.output = tempfile.TemporaryDirectory()
        os.environ.update(MOCK_MODE="1", OUTPUT_DIR=cls.output.name)
        cls.server = importlib.import_module("gnm_server")
        cls.client = TestClient(cls.server.app).__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None, None, None)
        cls.output.cleanup()

    def _submit(self, images, request=None, expect=202):
        files = [("plate", (name, data, "application/octet-stream")) for name, data in images]
        response = self.client.post("/fit", files=files, data={"request": json.dumps(request or {})})
        self.assertEqual(response.status_code, expect, response.text)
        return response.json()

    def _wait(self, job_id):
        for _ in range(100):
            job = self.client.get(f"/jobs/{job_id}").json()
            if job["status"] not in ("queued", "running"):
                return job
            time.sleep(0.05)
        self.fail(f"job {job_id} did not finish")

    def _download(self, job_id):
        response = self.client.get(f"/jobs/{job_id}/download")
        self.assertEqual(response.status_code, 200, response.text)
        return np.load(io.BytesIO(response.content))

    def test_health_reports_mock_mode(self):
        self.assertEqual(self.client.get("/health").json(),
                         {"status": "ok", "mock_mode": True, "models_loaded": False})

    def test_photo_with_a_camera_gives_one_row(self):
        job = self._wait(self._submit([("photo.png", _png(value=1))], _camera(1))["job_id"])
        self.assertEqual((job["status"], job["frames"], job["cached"], job["focal_length"]),
                         ("done", 1, False, [80.0, 80.0]))
        result = self._download(job["job_id"])
        self.assertEqual({name: result[name].shape for name in result.files},
                         {"identity": (1, 253), "expression": (1, 383), "rotations": (1, 4, 3),
                          "translation": (1, 3), "version": ()})
        self.assertEqual(str(result["version"]), "4.0")

    def test_image_sequence_gives_one_row_per_image(self):
        images = [(f"frame_{i:04d}.png", _png(value=10 + i)) for i in range(3)]
        job = self._wait(self._submit(images, _camera(3))["job_id"])
        self.assertEqual(job["frames"], 3)
        self.assertEqual(self._download(job["job_id"])["expression"].shape, (3, 383))

    def test_frames_keeps_the_first_frames_of_the_plate(self):
        images = [(f"frame_{i:04d}.png", _png(value=20 + i)) for i in range(3)]
        job = self._wait(self._submit(images, {**_camera(2), "frames": 2})["job_id"])
        self.assertEqual(self._download(job["job_id"])["expression"].shape, (2, 383))
        detail = self._submit(images, {"frames": 4}, expect=422)["detail"]
        self.assertIn("The plate has 3 frames, so it cannot give 4", detail)

    def test_only_the_frames_asked_for_are_decoded(self):
        import mediapy
        video = np.stack([np.full((48, 64, 3), 40 * i, np.uint8) for i in range(5)])
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder, "clip.mp4")
            mediapy.write_video(path, video, fps=10)
            data = path.read_bytes()
        frames = self.server._plate_frames([("clip.mp4", data)], 2)
        self.assertEqual(frames.shape, (2, 48, 64, 3))
        np.testing.assert_allclose(frames.mean(axis=(1, 2, 3)), [0, 40], atol=4)
        held = frames if frames.base is None else frames.base
        self.assertEqual(held.nbytes, frames.nbytes)  # keeps no more than it returns
        self.assertEqual(len(self.server._plate_frames([("clip.mp4", data)])), 5)

    def test_unequal_known_focal_lengths_are_kept(self):
        camera = _camera(1)
        camera["intrinsics"] = [[[80.0, 0, 32.0], [0, 100.0, 24.0], [0, 0, 1]]]
        job = self._wait(self._submit([("photo.png", _png(value=7))], camera)["job_id"])
        self.assertEqual(job["focal_length"], [80.0, 100.0])
        cached = self._wait(self._submit([("photo.png", _png(value=7))], camera)["job_id"])
        self.assertEqual((cached["cached"], cached["focal_length"]), (True, [80.0, 100.0]))

    def test_a_scaled_plate_scales_the_camera(self):
        # A half-size proxy, a larger plate, and a rounded proxy and camera.
        for size, camera_size in (((64, 48), (128, 96)), ((64, 48), (32, 24)),
                                  ((85, 48), (192, 108)), ((4096, 2160), (854, 450))):
            with self.subTest(size=size, camera_size=camera_size):
                request = self.server.FitRequest(**_camera(1, *camera_size, focal=80.0))
                frames = np.zeros((1, size[1], size[0], 3), np.uint8)
                intrinsics, world_to_camera = self.server._cameras(request, frames)
                x, y = size[0] / camera_size[0], size[1] / camera_size[1]
                np.testing.assert_allclose(
                    intrinsics, [[[80 * x, 0, size[0] / 2], [0, 80 * y, size[1] / 2], [0, 0, 1]]])
                np.testing.assert_array_equal(world_to_camera, request.world_to_camera)

    def test_plate_without_a_camera(self):
        job = self._wait(self._submit([("photo.png", _png(value=2))])["job_id"])
        self.assertEqual((job["status"], job["image_size"], job["focal_length"]),
                         ("done", [64, 48], [64.0, 64.0]))

    def test_identical_requests_come_from_the_cache_unless_forced(self):
        images, camera = [("photo.png", _png(value=3))], _camera(1)
        first = self._wait(self._submit(images, camera)["job_id"])
        second = self._wait(self._submit(images, camera)["job_id"])
        forced = self._wait(self._submit(images, {**camera, "force": True})["job_id"])
        moved = self._wait(self._submit(images, _camera(1, focal=90.0))["job_id"])
        accurate = self._wait(self._submit(images, {**camera, "accurate_tracking": True})["job_id"])
        self.assertEqual([job["cached"] for job in (first, second, forced, moved, accurate)],
                         [False, True, False, False, False])

    def test_requests_that_do_not_match_the_plate_are_rejected(self):
        two = [("a.png", _png()), ("b.png", _png())]
        changing = _camera(2)
        changing["intrinsics"][1] = [[90.0, 0, 32], [0, 90.0, 24], [0, 0, 1]]
        unfinite = _camera(1)
        unfinite["world_to_camera"][0] = [[float("nan")] * 4] * 4
        for images, request, message in (
            ([("a.png", _png())], unfinite, "NaN or infinite"),
            ([("a.png", _png())], {**_camera(1), "intrinsics": [{}]}, "intrinsics.0"),
            ([("a.png", _png())], {**_camera(1), "world_to_camera": [[["x"]]]}, "world_to_camera.0"),
            ([("a.png", _png())], {"frames": 0}, "frames must be at least 1"),
            (two, _camera(1), "The plate has 2 frames"),
            ([("a.png", _png())], _camera(1, width=100), "different aspect ratios"),
            ([("a.png", _png())], _camera(1, width=66), "different aspect ratios"),
            ([("a.png", _png())], {**_camera(1), "image_size": [0, 0]}, "Send image_size"),
            ([("a.png", _png())], {**_camera(1), "image_size": None}, "Send image_size"),
            (two, changing, "focal length must be fixed"),
            ([("a.png", _png()), ("b.png", _png(width=32))], None, "differ in size"),
            ([("a.png", _png()), ("b.mp4", b"")], None, "not both"),
            ([("a.png", _png())], {"intrinsics": _camera(1)["intrinsics"]}, "or neither"),
            ([("a.png", b"not an image")], None, "a.png: not a readable image or video"),
            ([("a.mp4", b"not a video")], None, "a.mp4: not a readable image or video"),
        ):
            detail = self._submit(images, request, expect=422)["detail"]
            self.assertIn(message, detail)

    def test_a_request_waiting_for_an_identical_fit_uses_its_result(self):
        mock_fit = self.server._mock_fit

        def slow_fit(frames, intrinsics):
            time.sleep(0.5)
            return mock_fit(frames, intrinsics)

        self.server._mock_fit = slow_fit
        try:
            images, camera = [("photo.png", _png(value=4))], _camera(1)
            first = self._submit(images, camera)["job_id"]
            second = self._submit(images, camera)["job_id"]
            jobs = [self._wait(first), self._wait(second)]
        finally:
            self.server._mock_fit = mock_fit
        self.assertEqual([job["cached"] for job in jobs], [False, True])
        self.assertEqual(list(pathlib.Path(self.output.name).glob("*.partial.*")), [])

    def test_cancelling_a_queued_job_frees_its_frames(self):
        mock_fit, plate_frames = self.server._mock_fit, self.server._plate_frames
        release, plates = threading.Event(), []

        def held_fit(frames, intrinsics):
            release.wait(10)
            return mock_fit(frames, intrinsics)

        def watched_plate(*args):
            frames = plate_frames(*args)
            plates.append(weakref.ref(frames))
            return frames

        self.server._mock_fit, self.server._plate_frames = held_fit, watched_plate
        try:
            running = self._submit([("photo.png", _png(value=7))])["job_id"]
            queued = self._submit([("photo.png", _png(value=8))])["job_id"]
            self.assertEqual(self.client.post(f"/jobs/{queued}/cancel").json()["status"], "cancelled")
            for _ in range(40):
                gc.collect()
                if plates[1]() is None:
                    break
                time.sleep(0.05)
            self.assertIsNone(plates[1](), "freed while the other fit still runs")
            self.assertEqual(self.client.get(f"/jobs/{running}").json()["status"], "running")
        finally:
            release.set()
            self.server._mock_fit, self.server._plate_frames = mock_fit, plate_frames
        self.assertEqual(self._wait(running)["status"], "done")
        after = self._submit([("photo.png", _png(value=8))])["job_id"]
        self.assertEqual(self._wait(after)["status"], "done", "the queue still moves")

    def test_a_result_that_is_not_finite_fails_and_keeps_the_cache(self):
        images = [("photo.png", _png(value=60))]
        good = self._wait(self._submit(images)["job_id"])
        mock_fit = self.server._mock_fit

        def broken_fit(frames, intrinsics):
            result, focal = mock_fit(frames, intrinsics)
            result["expression"][0, 0] = np.nan
            return result, focal

        self.server._mock_fit = broken_fit
        try:
            job = self._wait(self._submit(images, {"force": True})["job_id"])
            other = self._wait(self._submit([("photo.png", _png(value=61))])["job_id"])
        finally:
            self.server._mock_fit = mock_fit
        for failed in (job, other):
            self.assertEqual(failed["status"], "failed")
            self.assertIn("expression has values that are not finite", failed["error"])
        cached = self._wait(self._submit(images)["job_id"])
        self.assertEqual((good["status"], cached["status"], cached["cached"]),
                         ("done", "done", True))
        self.assertTrue(np.isfinite(self._download(cached["job_id"])["expression"]).all())

    @staticmethod
    def _full_disk(path, **arrays):
        path.write_bytes(b"part of a result")
        raise OSError("disk full")

    def test_a_failed_write_leaves_no_partial_files(self):
        with mock.patch.object(self.server.np, "savez", side_effect=self._full_disk) as savez:
            job = self._wait(self._submit([("photo.png", _png(value=5))], _camera(1))["job_id"])
        self.assertIn(".partial", savez.call_args.args[0].name)
        self.assertEqual((job["status"], job["error"]), ("failed", "disk full"))
        self.assertEqual(list(pathlib.Path(self.output.name).glob("*.partial.*")), [])

    def test_each_job_keeps_its_own_result_and_the_cache_stays_whole(self):
        mock_fit, savez, runs = self.server._mock_fit, np.savez, []

        def numbered_fit(frames, intrinsics):
            # Each run's focal length and translation carry its number.
            runs.append(len(runs) + 1)
            result, _ = mock_fit(frames, intrinsics)
            result["translation"][:] = runs[-1]
            return result, [float(runs[-1])] * 2

        def write(path, **arrays):
            (self._full_disk if runs[-1] == 2 else savez)(path, **arrays)

        def number(job_id):
            return float(self._download(job_id)["translation"][0, 0])

        images, camera = [("photo.png", _png(value=6))], _camera(1)
        with mock.patch.object(self.server, "_mock_fit", numbered_fit), \
                mock.patch.object(self.server.np, "savez", write):
            first = self._wait(self._submit(images, camera)["job_id"])
            failed = self._wait(self._submit(images, {**camera, "force": True})["job_id"])
            cached = self._wait(self._submit(images, camera)["job_id"])
            third = self._wait(self._submit(images, {**camera, "force": True})["job_id"])
            cached_again = self._wait(self._submit(images, camera)["job_id"])
        self.assertEqual((failed["status"], failed["error"]), ("failed", "disk full"))
        self.assertEqual((cached["focal_length"][0], number(cached["job_id"])), (1.0, 1.0),
                         "a failed forced fit leaves the cache as it was")
        self.assertEqual((cached_again["focal_length"][0], number(cached_again["job_id"])),
                         (3.0, 3.0), "metadata and result change together")
        self.assertEqual((number(first["job_id"]), number(third["job_id"])), (1.0, 3.0),
                         "an earlier job's download is not overwritten")

    def test_unknown_jobs_and_unfinished_downloads(self):
        self.assertEqual(self.client.get("/jobs/nope").status_code, 404)
        self.assertEqual(self.client.get("/jobs/nope/download").status_code, 404)
        self.server._jobs["waiting"] = {"status": "running", "started_at": time.monotonic()}
        self.assertEqual(self.client.get("/jobs/waiting/download").status_code, 409)
        cancelled = self.client.post("/jobs/waiting/cancel").json()
        self.assertEqual(cancelled["status"], "cancelled")
        self.assertEqual(self.client.get("/jobs/waiting/download").status_code, 409)


if __name__ == "__main__":
    unittest.main()

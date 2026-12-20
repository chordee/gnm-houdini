import json
import os
import pathlib
import tempfile
import unittest

import hou
import numpy as np

import gnm_camera
import gnm_fit_client

HDA = pathlib.Path(__file__).resolve().parents[1] / "houdini" / "otls" / "gnm.gnm_head.1.0.hda"
# Set to a running server, such as the mock one, to test the round trip.
SERVER = os.environ.get("GNM_SERVER_URL")


class FitClientTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        hou.hda.installFile(str(HDA))

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.geo = hou.node("/obj").createNode("geo")
        self.head = self.geo.createNode("gnm::gnm_head::1.0")
        self.head.parm("fit_range1").deleteAllKeyframes()
        self.head.parm("fit_range2").deleteAllKeyframes()
        self.head.parmTuple("fit_range").set((5, 7))

    def tearDown(self):
        self.geo.destroy()
        self.folder.cleanup()

    def _files(self, *names):
        for name in names:
            pathlib.Path(self.folder.name, name).write_bytes(b"plate")
        return self.folder.name.replace("\\", "/")

    def _camera(self):
        camera = hou.node("/obj").createNode("cam")
        self.addCleanup(camera.destroy)
        camera.parmTuple("res").set((64, 48))
        camera.parm("tx").setExpression("$F * 0.1")
        return camera

    def test_a_photo_is_one_frame_at_the_start_of_the_range(self):
        folder = self._files("photo.jpg")
        self.head.parm("fit_plate").set(f"{folder}/photo.jpg")
        self.assertEqual(gnm_fit_client.plate_frames(self.head), ([f"{folder}/photo.jpg"], [5]))

    def test_a_sequence_covers_the_range(self):
        folder = self._files("frame_0005.png", "frame_0006.png", "frame_0007.png")
        self.head.parm("fit_plate").set(folder + "/frame_$F4.png")
        paths, frames = gnm_fit_client.plate_frames(self.head)
        self.assertEqual(frames, [5, 6, 7])
        self.assertEqual(paths, [f"{folder}/frame_{f:04d}.png" for f in (5, 6, 7)])

    def test_a_video_is_one_file_for_the_range(self):
        folder = self._files("plate.mp4")
        self.head.parm("fit_plate").set(f"{folder}/plate.mp4")
        self.assertEqual(gnm_fit_client.plate_frames(self.head), ([f"{folder}/plate.mp4"], [5, 6, 7]))

    def test_plate_errors(self):
        folder = self._files("frame_0005.png")
        for plate, message in (("", "Choose a plate"),
                               (folder + "/frame_$F4.png", "2 plate file(s) not found")):
            self.head.parm("fit_plate").set(plate)
            with self.assertRaisesRegex(ValueError, message.replace("(", r"\(").replace(")", r"\)")):
                gnm_fit_client.plate_frames(self.head)

    def test_the_request_holds_the_camera_at_each_frame(self):
        camera = self._camera()
        self.head.parm("fit_camera").set(camera.path())
        request = gnm_fit_client.fit_request(self.head, [5, 6])
        self.assertEqual((request["frames"], request["image_size"]), (2, [64, 48]))
        for frame, matrix in zip((5, 6), request["world_to_camera"]):
            expected = gnm_camera.opencv_camera(camera, frame)["world_to_camera"]
            np.testing.assert_allclose(matrix, expected)
        self.assertNotEqual(request["world_to_camera"][0], request["world_to_camera"][1])
        json.dumps(request)

    def test_without_a_camera_the_request_has_only_the_frame_count(self):
        self.head.parm("fit_force").set(1)
        self.head.parm("fit_accurate").set(1)
        self.assertEqual(gnm_fit_client.fit_request(self.head, [5, 6, 7]),
                         {"frames": 3, "force": True, "accurate_tracking": True})

    def test_applying_a_result_zeroes_what_adds_to_it(self):
        self.head.parm("semantic_strength").set(0.5)
        self.head.parm("openxr_file").set("faces.json")
        changed = gnm_fit_client.apply_result(self.head, "$HIP/gnm_fit/a.npz", 5)
        self.assertEqual(changed, ["Identity Strength", "Identity Semantic Strength", "OpenXR File"])
        self.assertEqual(self.head.parm("gnm_file").unexpandedString(), "$HIP/gnm_fit/a.npz")
        self.assertEqual(self.head.evalParm("gnm_file_start"), 5)
        for name in ("strength", "exp_strength", "semantic_strength", "semantic_expression_strength"):
            self.assertEqual(self.head.evalParm(name), 0.0)
        self.assertEqual(self.head.evalParm("openxr_file"), "")
        hou.undos.performUndo()
        self.assertEqual((self.head.evalParm("strength"), self.head.evalParm("gnm_file")),
                         (1.0, ""), "one undo puts everything back")

    @unittest.skipUnless(SERVER, "set GNM_SERVER_URL to a running server")
    def test_round_trip_through_the_server(self):
        from PIL import Image
        paths = []
        for i in range(2):
            path = os.path.join(self.folder.name, f"frame_{i + 5:04d}.png")
            Image.fromarray(np.full((48, 64, 3), 40 * i, np.uint8)).save(path)
            paths.append(path)
        camera = self._camera()
        self.head.parm("fit_camera").set(camera.path())
        self.head.parm("fit_force").set(1)
        job_id = gnm_fit_client.submit(SERVER, paths, gnm_fit_client.fit_request(self.head, [5, 6]))
        status = gnm_fit_client.wait(SERVER, job_id, lambda status: True, interval=0.2)
        self.assertEqual((status["status"], status["frames"]), ("done", 2))
        name = gnm_fit_client.download(SERVER, job_id, self.folder.name)
        result = np.load(os.path.join(self.folder.name, name))
        self.assertEqual(result["expression"].shape, (2, 383))
        with self.assertRaisesRegex(ValueError, "image size"):
            gnm_fit_client.submit(SERVER, paths, {**gnm_fit_client.fit_request(
                self.head, [5, 6]), "image_size": [10, 10]})

    def _press_fit(self, camera=True, **replacements):
        """Presses Fit and waits for its thread, standing in for hdefereval,
        which exists only in graphical Houdini. Returns the messages shown and
        the jobs cancelled on the server."""
        import queue
        import sys
        import threading
        import time
        import types
        from unittest import mock
        from PIL import Image
        Image.fromarray(np.zeros((48, 64, 3), np.uint8)).save(
            os.path.join(self.folder.name, "photo.png"))
        folder = self.folder.name.replace("\\", "/")
        self.head.parm("fit_plate").set(folder + "/photo.png")
        if camera:
            self.head.parm("fit_camera").set(self._camera().path())
        self.head.parm("fit_server").set(SERVER or "http://unused")
        self.head.parm("fit_output").set(folder + "/results")
        self.head.parm("fit_force").set(1)
        # Like hdefereval, run the thread's calls on this, the main thread:
        # HOM, and undo groups in particular, work only there.
        calls = queue.Queue()

        def in_main(function, *args):
            answer = queue.Queue()
            calls.put((function, args, answer))
            failed, value = answer.get()
            if failed:
                raise value
            return value

        main_thread = types.SimpleNamespace(
            executeInMainThreadWithResult=in_main,
            executeDeferred=lambda function, *args: calls.put((function, args, None)))
        messages, cancelled = [], []
        replacements.update(
            _message=lambda text, error=False: messages.append((text, error)),
            _cancel_on_server=lambda url, job_id: cancelled.append(job_id))
        with mock.patch.dict(sys.modules, {"hdefereval": main_thread}), \
                mock.patch.multiple(gnm_fit_client, **replacements):
            before = set(threading.enumerate())
            gnm_fit_client.fit(self.head)
            workers = set(threading.enumerate()) - before
            deadline = time.monotonic() + 30
            while (any(w.is_alive() for w in workers) or not calls.empty()) \
                    and time.monotonic() < deadline:
                try:
                    function, args, answer = calls.get(timeout=0.05)
                except queue.Empty:
                    continue
                try:
                    value = (False, function(*args))
                except Exception as exc:
                    value = (True, exc)
                if answer is not None:
                    answer.put(value)
                elif value[0]:
                    raise value[1]
        return messages, cancelled

    @unittest.skipUnless(SERVER, "set GNM_SERVER_URL to a running server")
    def test_the_fit_button_fills_in_the_gnm_file(self):
        messages, _ = self._press_fit()
        self.assertEqual(len(messages), 1, messages)
        self.assertFalse(messages[0][1], messages[0][0])
        self.assertIn("Set to 0 or cleared, since they add to the fit: Identity Strength", messages[0][0])
        self.assertTrue(os.path.isfile(self.head.evalParm("gnm_file")))
        self.assertEqual(self.head.evalParm("gnm_file_start"), 5)
        self.assertEqual(self.head.evalParm("fit_job"), "")
        self.assertTrue(self.head.evalParm("fit_status").startswith("Done"))
        self.assertEqual(len(self.head.geometry().points()), 17821)
        hou.undos.performUndo()
        self.assertEqual((self.head.evalParm("gnm_file"), self.head.evalParm("strength")), ("", 1.0),
                         "one undo reverts the fit, and Status updates are not undo steps")

    def test_the_estimated_camera_projects_as_the_fit_assumed(self):
        self.geo.parmTuple("t").set((1.0, 2.0, 3.0))
        camera = gnm_fit_client.estimated_camera(self.head, 500.0, (384, 480), "$HIP/plate.jpg")
        self.addCleanup(camera.destroy)
        converted = gnm_camera.opencv_camera(camera, 1)
        np.testing.assert_allclose(
            converted["intrinsics"], [[500.0, 0.0, 192.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
        # At the head object's origin, looking down -z, so the head's own
        # coordinates are what the fit's camera saw.
        expected = np.diag([1.0, -1.0, -1.0, 1.0])
        expected[:3, 3] = -np.diag([1.0, -1.0, -1.0]) @ [1.0, 2.0, 3.0]
        np.testing.assert_allclose(converted["world_to_camera"], expected, atol=1e-9)
        self.assertEqual(camera.parm("vm_background").unexpandedString(), "$HIP/plate.jpg")
        again = gnm_fit_client.estimated_camera(self.head, 600.0, (384, 480), "$HIP/plate.jpg")
        self.assertEqual(again, camera, "a second fit updates the same camera")
        self.assertAlmostEqual(gnm_camera.opencv_camera(camera, 1)["intrinsics"][0, 0], 600.0)

    def _estimated_camera(self, head, focal=500.0):
        camera = gnm_fit_client.estimated_camera(head, focal, (384, 480), "plate.jpg")
        path = camera.path()
        self.addCleanup(lambda: hou.node(path) and hou.node(path).destroy())
        return camera

    def test_each_head_keeps_its_own_camera(self):
        # Paths that would read alike if joined with underscores.
        heads = []
        for object_name, head_name in (("head_a", "gnm_head"), ("head", "a_gnm_head")):
            geo = hou.node("/obj").createNode("geo", object_name)
            self.addCleanup(geo.destroy)
            heads.append(geo.createNode("gnm::gnm_head::1.0", head_name))
        cameras = [self._estimated_camera(head) for head in heads]
        self.assertNotEqual(cameras[0], cameras[1])
        self.assertEqual([camera.inputs()[0] for camera in cameras],
                         [head.creator() for head in heads])
        self.assertEqual(self._estimated_camera(heads[0], 600.0), cameras[0])

    def test_a_taken_name_does_not_lead_to_a_new_camera_each_fit(self):
        taken = hou.node("/obj").createNode(
            "null", f"{self.geo.name()}_{self.head.name()}_fit_camera")
        self.addCleanup(taken.destroy)
        first = self._estimated_camera(self.head)
        self.assertEqual(self._estimated_camera(self.head, 600.0), first)
        self.assertEqual(taken.type().name(), "null")

    def test_the_background_keeps_hip_only_while_it_finds_the_plate(self):
        hip = hou.text.expandString("$HIP")
        self.assertEqual(gnm_fit_client.plate_path("$HIP/plate/frame_$F4.jpg", hip),
                         "$HIP/plate/frame_$F4.jpg")
        for plate, expected in (("$HIP/plate/frame_$F4.jpg", "D:/old/plate/frame_$F4.jpg"),
                                ("${HIP}/frame_$F4.jpg", "D:/old/frame_$F4.jpg"),
                                ("$HIP_PLATES/frame_$F4.jpg", "$HIP_PLATES/frame_$F4.jpg")):
            self.assertEqual(gnm_fit_client.plate_path(plate, "D:/old"), expected)

    def test_an_error_while_applying_is_reported(self):
        messages, _ = self._press_fit(
            camera=False,
            submit=lambda url, paths, request: "job-1",
            wait=lambda url, job_id, keep_waiting: {
                "status": "done", "frames": 1, "elapsed": 1.0, "cached": False,
                "focal_length": None, "image_size": [64, 48]},
            download=lambda url, job_id, folder: "result.npz")
        self.assertEqual(len(messages), 1, messages)
        self.assertTrue(messages[0][1], messages[0][0])
        self.assertEqual(self.head.evalParm("fit_job"), "")
        self.assertTrue(self.head.evalParm("fit_status").startswith("Error: "))

    @unittest.skipUnless(SERVER, "set GNM_SERVER_URL to a running server")
    def test_a_fit_without_a_camera_builds_one(self):
        messages, _ = self._press_fit(camera=False)
        camera = self.geo.parent().node(f"{self.geo.name()}_{self.head.name()}_fit_camera")
        self.assertIsNotNone(camera, messages)
        self.assertIn(f"assumed {camera.path()}", messages[0][0])
        self.assertEqual(camera.evalParmTuple("res"), (64, 48))
        self.assertAlmostEqual(gnm_camera.opencv_camera(camera, 5)["intrinsics"][0, 0], 64.0, places=4)
        hou.undos.performUndo()
        self.assertIsNone(self.geo.parent().node(f"{self.geo.name()}_{self.head.name()}_fit_camera"), "one undo removes it")
        self.assertEqual(self.head.evalParm("gnm_file"), "")

    def test_cancel_while_sending_cancels_the_job_once_it_is_named(self):
        def submit(url, paths, request):
            self.assertTrue(self.head.evalParm("fit_job").startswith("sending-"))
            gnm_fit_client.cancel(self.head)
            return "job-1"

        messages, cancelled = self._press_fit(submit=submit)
        self.assertEqual((messages, cancelled), ([], ["job-1"]))
        self.assertEqual(self.head.evalParm("fit_status"), "Cancelled")
        self.assertEqual(self.head.evalParm("gnm_file"), "")

    def test_cancel_while_downloading_applies_nothing(self):
        def download(url, job_id, folder):
            gnm_fit_client.cancel(self.head)
            return "result.npz"

        messages, cancelled = self._press_fit(
            submit=lambda url, paths, request: "job-1",
            wait=lambda url, job_id, keep_waiting: {
                "status": "done", "frames": 1, "elapsed": 1.0, "cached": False},
            download=download)
        self.assertEqual((messages, cancelled), ([], ["job-1"]))
        self.assertEqual(self.head.evalParm("gnm_file"), "")
        self.assertEqual(self.head.evalParm("strength"), 1.0)

    def test_a_failed_upload_is_reported(self):
        def submit(url, paths, request):
            raise ValueError("The camera's image size is not the plate's.")

        messages, _ = self._press_fit(submit=submit)
        self.assertEqual(messages, [("The camera's image size is not the plate's.", True)])
        self.assertEqual(self.head.evalParm("fit_job"), "")
        self.assertTrue(self.head.evalParm("fit_status").startswith("Error: "))

    def test_the_result_path_keeps_hip_only_while_it_finds_the_file(self):
        here = hou.text.expandString("$HIP/gnm_fit")
        self.assertEqual(gnm_fit_client.result_path("$HIP/gnm_fit", here, "a.npz"),
                         "$HIP/gnm_fit/a.npz")
        self.assertEqual(gnm_fit_client.result_path("$HIP/gnm_fit", "D:/old/gnm_fit", "a.npz"),
                         "D:/old/gnm_fit/a.npz")

if __name__ == "__main__":
    unittest.main()

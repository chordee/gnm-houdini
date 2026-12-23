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
        changed, camera = gnm_fit_client.apply_fit(self.head, "$HIP/gnm_fit/a.npz", 5)
        self.assertEqual(changed, ["Identity Strength", "Identity Semantic Strength", "OpenXR File"])
        self.assertIsNone(camera)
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
        with np.load(os.path.join(self.folder.name, name)) as result:
            self.assertEqual(result["expression"].shape, (2, 383))
        with self.assertRaisesRegex(ValueError, "different aspect ratios"):
            gnm_fit_client.submit(SERVER, paths, {**gnm_fit_client.fit_request(
                self.head, [5, 6]), "image_size": [10, 10]})
        camera.parmTuple("res").set((128, 96))  # the plate is then a half-size proxy
        proxy = gnm_fit_client.submit(SERVER, paths, gnm_fit_client.fit_request(self.head, [5, 6]))
        status = gnm_fit_client.wait(SERVER, proxy, lambda status: True, interval=0.2)
        self.assertEqual(status["status"], "done")

    def _press_fit(self, camera=True, output="results", **replacements):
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
        self.head.parm("fit_output").set(f"{folder}/{output}")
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

    def test_fit_changes_only_this_head_on_every_frame(self):
        self.head.parm("strength").setExpression('ch("../scale")')
        self.head.parm("exp_strength").setExpression("$F - 1")
        hou.setFrame(1)
        changed, _ = gnm_fit_client.apply_fit(self.head, "a.npz", 1)
        self.assertEqual(changed, ["Identity Strength", "Exp Strength"])
        self.assertEqual(self.geo.evalParm("scale"), 1.0, "the referenced source keeps its value")
        for frame in (1, 2, 10):
            self.assertEqual(self.head.parm("strength").evalAtFrame(frame), 0.0)
            self.assertEqual(self.head.parm("exp_strength").evalAtFrame(frame), 0.0)
        hou.undos.performUndo()
        self.assertEqual(self.head.parm("exp_strength").evalAtFrame(3), 2.0, "undo restores it")
        self.assertEqual(self.head.parm("strength").expression(), 'ch("../scale")')

    def test_a_locked_parameter_fit_leaves_alone_does_not_stop_it(self):
        self.head.parm("exp_strength").set(0.0)
        self.head.parm("exp_strength").lock(True)
        changed, _ = gnm_fit_client.apply_fit(self.head, "a.npz", 5)
        self.assertEqual(changed, ["Identity Strength"])
        self.assertEqual(self.head.evalParm("gnm_file"), "a.npz")

    def test_a_failed_fit_changes_nothing(self):
        self.head.parm("gnm_file_start").lock(True)
        with self.assertRaisesRegex(ValueError, "locked parameters: gnm_file_start"):
            gnm_fit_client.apply_fit(self.head, "a.npz", 5)
        self.assertEqual(self.head.evalParm("gnm_file"), "")
        self.head.parm("gnm_file_start").lock(False)

        camera = self._estimated_camera(self.head)
        camera.parm("tx").setKeyframe(hou.Keyframe(0.5, hou.frameToTime(1)))
        camera.parm("focal").lock(True)
        with self.assertRaises(hou.PermissionError):
            gnm_fit_client.apply_fit(self.head, "a.npz", 5, ((600.0, 600.0), (768, 960), "p.jpg"))
        self.assertEqual(self.head.evalParm("gnm_file"), "", "the head is put back")
        self.assertEqual(self.head.evalParm("strength"), 1.0)
        self.assertEqual(len(camera.parm("tx").keyframes()), 1, "the camera keeps its keys")
        self.assertEqual(camera.evalParmTuple("res"), (384, 480))

    def test_a_head_in_a_moved_object_sees_the_camera_from_its_object(self):
        camera = self._camera()
        self.geo.parmTuple("t").set((1.0, 0.5, -2.0))
        self.geo.parmTuple("r").set((0.0, 30.0, 10.0))
        self.head.parm("fit_camera").set(camera.path())
        request = gnm_fit_client.fit_request(self.head, [5])
        local = np.array([[0.1, 0.2, -0.3], [-0.05, 0.0, 0.1]])
        world = np.c_[local, np.ones(2)] @ np.asarray(self.geo.worldTransform().asTupleOfTuples())
        expected = (gnm_camera.opencv_camera(camera, 5)["world_to_camera"] @ world.T)[:3]
        actual = (np.asarray(request["world_to_camera"][0]) @ np.c_[local, np.ones(2)].T)[:3]
        np.testing.assert_allclose(actual, expected, atol=1e-9)
        self.geo.parm("scale").set(1.5)
        with self.assertRaisesRegex(ValueError, "scaled, sheared, or mirrored"):
            gnm_fit_client.fit_request(self.head, [5])
        self.head.parm("fit_camera").set("")
        with self.assertRaisesRegex(ValueError, "scaled, sheared, or mirrored"):
            gnm_fit_client.fit_request(self.head, [5])

    def test_a_replacement_head_at_the_same_path_gets_a_new_camera(self):
        first = self._estimated_camera(self.head)
        name = self.head.name()
        self.head.setName("renamed")
        replacement = self.geo.createNode("gnm::gnm_head::1.0", name)
        second = self._estimated_camera(replacement)
        self.assertNotEqual(second, first)
        self.assertEqual(first.userData("gnm_fit_head"), f"{self.geo.path()}/{name}")
        copy = hou.copyNodesTo([replacement], self.geo)[0]
        self.assertNotIn(self._estimated_camera(copy), (first, second))

    def test_a_copy_that_takes_the_original_path_gets_a_new_camera(self):
        first = self._estimated_camera(self.head)
        first.parm("tx").setKeyframe(hou.Keyframe(0.5, hou.frameToTime(1)))
        name = self.head.name()
        self.head.setName("renamed")
        copy = hou.copyNodesTo([self.head], self.geo)[0]
        copy.setName(name)
        self.assertNotEqual(self._estimated_camera(copy), first)
        self.assertEqual(len(first.parm("tx").keyframes()), 1, "the original camera keeps its keys")

    def test_copying_a_head_leaves_its_camera_with_it(self):
        first = self._estimated_camera(self.head)
        hou.copyNodesTo([self.head], self.geo)
        self.assertEqual(self._estimated_camera(self.head), first)

    def test_a_copy_of_the_camera_is_left_alone(self):
        first = self._estimated_camera(self.head)
        copy = hou.copyNodesTo([first], first.parent())[0]
        copy.parm("tx").setKeyframe(hou.Keyframe(0.5, hou.frameToTime(1)))
        first.setName("renamed_camera")
        self.assertEqual(self._estimated_camera(self.head), first)
        first.destroy()
        second = self._estimated_camera(self.head)
        self.assertNotEqual(second, copy)
        self.assertEqual(len(copy.parm("tx").keyframes()), 1)
        self.assertEqual(self._estimated_camera(self.head), second)

    def test_a_scene_from_before_the_camera_was_named_finds_it(self):
        first = self._estimated_camera(self.head)
        self.head.parm("fit_estimated_camera").set("")
        self.assertEqual(self._estimated_camera(self.head), first)

    def test_a_new_fit_resets_what_turns_the_camera(self):
        camera = self._estimated_camera(self.head)
        target = self.geo.parent().createNode("null")
        self.addCleanup(target.destroy)
        target.parm("tx").set(3)
        camera.parm("lookatpath").set(target.path())
        self._estimated_camera(self.head)
        np.testing.assert_allclose(camera.worldTransform().asTuple(),
                                   self.geo.worldTransform().asTuple(), atol=1e-6)

    def test_a_copied_head_does_not_cancel_the_original_job(self):
        self.head.parm("fit_job").set("abc")
        self.head.parm("fit_status").set("Running, 5 s")
        copy = hou.copyNodesTo([self.head], self.geo)[0]
        self.assertEqual((copy.evalParm("fit_job"), copy.evalParm("fit_status")), ("", ""))
        self.assertEqual(self.head.evalParm("fit_job"), "abc")

    def test_heads_that_share_a_token_keep_their_cameras_when_a_scene_opens(self):
        # Scenes from before copies dropped their token can hold such heads.
        self._estimated_camera(self.head)
        copy = hou.copyNodesTo([self.head], self.geo)[0]
        copy.setUserData("gnm_fit_token", self.head.userData("gnm_fit_token"))
        self._estimated_camera(copy)
        heads = [self.head.path(), copy.path()]
        cameras = [self._estimated_camera(head).path() for head in (self.head, copy)]
        self.assertNotEqual(*cameras)
        self.addCleanup(hou.hipFile.setName, hou.hipFile.path())
        geo, scene = self.geo.path(), f"{self._files()}/old.hip"
        hou.hipFile.save(scene)
        hou.hipFile.load(scene, suppress_save_prompt=True)
        self.geo = hou.node(geo)
        self.assertEqual(
            [self._estimated_camera(hou.node(head)).path() for head in heads], cameras)

    def test_the_estimated_camera_projects_as_the_fit_assumed(self):
        self.geo.parmTuple("t").set((1.0, 2.0, 3.0))
        camera = gnm_fit_client.estimated_camera(
            self.head, (500.0, 510.0), (384, 480), "$HIP/plate.jpg")
        self.addCleanup(camera.destroy)
        converted = gnm_camera.opencv_camera(camera, 1)
        np.testing.assert_allclose(
            converted["intrinsics"], [[500.0, 0.0, 192.0], [0.0, 510.0, 240.0], [0.0, 0.0, 1.0]])
        # At the head object's origin, looking down -z, so the head's own
        # coordinates are what the fit's camera saw.
        expected = np.diag([1.0, -1.0, -1.0, 1.0])
        expected[:3, 3] = -np.diag([1.0, -1.0, -1.0]) @ [1.0, 2.0, 3.0]
        np.testing.assert_allclose(converted["world_to_camera"], expected, atol=1e-9)
        self.assertEqual(camera.parm("vm_background").unexpandedString(), "$HIP/plate.jpg")
        again = gnm_fit_client.estimated_camera(
            self.head, (600.0, 600.0), (384, 480), "$HIP/plate.jpg")
        self.assertEqual(again, camera, "a second fit updates the same camera")
        self.assertAlmostEqual(gnm_camera.opencv_camera(camera, 1)["intrinsics"][0, 0], 600.0)

    def test_a_new_fit_resets_an_edited_estimated_camera(self):
        camera = self._estimated_camera(self.head)
        expected = gnm_camera.opencv_camera(camera, 1)
        camera.parm("aperture").setExpression("40 + $F")
        camera.parm("scale").set(2.0)
        camera.setPreTransform(hou.hmath.buildTranslate(0, 1, 0))
        self.assertEqual(self._estimated_camera(self.head), camera)
        for frame in (1, 10):
            actual = gnm_camera.opencv_camera(camera, frame)
            for name in ("intrinsics", "world_to_camera"):
                np.testing.assert_allclose(actual[name], expected[name], atol=1e-9)

    def test_status_updates_change_only_this_head(self):
        other = self.geo.createNode("gnm::gnm_head::1.0")
        other.parm("gnm_file").set("orig.npz")
        self.head.parm("fit_status").set(other.parm("gnm_file"))
        gnm_fit_client._note(self.head, "fit_status", "Done")
        self.assertEqual(self.head.evalParm("fit_status"), "Done")
        self.assertEqual(other.evalParm("gnm_file"), "orig.npz")

    def _estimated_camera(self, head, focal=500.0):
        camera = gnm_fit_client.estimated_camera(head, (focal, focal), (384, 480), "plate.jpg")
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

    def test_a_folder_that_changes_over_time_stays_where_the_file_is(self):
        self.addCleanup(hou.setFrame, hou.frame())
        hou.setFrame(1)
        self._press_fit(
            output="fit_`floor($F/10)`",
            submit=lambda url, paths, request: "job-1",
            wait=lambda url, job_id, keep_waiting: {
                "status": "done", "frames": 1, "elapsed": 1.0, "cached": False},
            download=lambda url, job_id, folder: "result.npz")
        found = self.head.parm("gnm_file")
        self.assertTrue(found.eval().endswith("/fit_0/result.npz"), found.eval())
        self.assertEqual(found.evalAtFrame(12), found.evalAtFrame(1))

    def test_a_job_cancelled_on_the_server_is_let_go(self):
        messages, cancelled = self._press_fit(
            submit=lambda url, paths, request: "job-1",
            wait=lambda url, job_id, keep_waiting: {"status": "cancelled", "elapsed": 1.0})
        self.assertEqual((messages, cancelled), ([], []))
        self.assertEqual((self.head.evalParm("fit_job"), self.head.evalParm("fit_status")),
                         ("", "Cancelled"))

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

    def test_fit_keeps_the_file_adjustments_and_reports_them(self):
        done = {"submit": lambda url, paths, request: "job-1",
                "wait": lambda url, job_id, keep_waiting: {
                    "status": "done", "frames": 1, "elapsed": 1.0, "cached": False},
                "download": lambda url, job_id, folder: "result.npz"}
        messages, _ = self._press_fit(**done)
        self.assertNotIn("Still applied", messages[0][0])

        strength, smooth = map(self.head.parm, ("gnm_file_exp_strength", "gnm_file_smooth"))
        strength.set(1.3)
        smooth.setExpression("$F - 1")
        hou.setFrame(1)
        messages, _ = self._press_fit(**done)
        self.assertIn("Still applied to the fit on the Files tab: Expression Strength 1.3,"
                      " Smooth Frames (animated).", messages[0][0])
        self.assertEqual((strength.eval(), smooth.evalAtFrame(4)), (1.3, 3))

    def test_a_job_left_behind_is_cancelled_on_the_server(self):
        def deleted():
            self.head.destroy()

        def newer_fit():
            self.head.parm("fit_job").set("job-2")

        for leave in (deleted, newer_fit):
            with self.subTest(leave.__name__):
                if leave is newer_fit:
                    self.head = self.geo.createNode("gnm::gnm_head::1.0")

                def wait(url, job_id, keep_waiting):
                    leave()
                    self.assertFalse(keep_waiting({"status": "running", "elapsed": 1.0}))

                messages, cancelled = self._press_fit(
                    submit=lambda url, paths, request: "job-1", wait=wait)
                self.assertEqual((messages, cancelled), ([], ["job-1"]))

    def test_fit_needs_a_server_and_a_download_folder(self):
        from unittest import mock
        self.head.parm("fit_plate").set(self._files("photo.png") + "/photo.png")
        hou.putenv("GNM_EMPTY_FOLDER", "")
        for name, value, text in (("fit_server", "", "Set Server"),
                                  ("fit_output", "", "Set Download Folder"),
                                  ("fit_output", "$GNM_EMPTY_FOLDER", "Set Download Folder")):
            with self.subTest(name=name, value=value), \
                    mock.patch.object(gnm_fit_client, "_message") as message, \
                    mock.patch.object(gnm_fit_client, "_follow") as follow:
                self.head.parm("fit_server").set("http://unused")
                self.head.parm("fit_output").set("$HIP/gnm_fit")
                self.head.parm(name).set(value)
                gnm_fit_client.fit(self.head)
                follow.assert_not_called()
                self.assertIn(text, message.call_args.args[0])
                self.assertEqual(self.head.evalParm("fit_job"), "")

    def test_a_broken_download_leaves_no_file(self):
        from unittest import mock

        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def raise_for_status(self):
                pass

            def iter_content(self, chunk_size):
                yield b"part of a result"
                raise ConnectionError("the connection dropped")

        with mock.patch.object(gnm_fit_client.requests, "get", return_value=Response()), \
                self.assertRaises(ConnectionError):
            gnm_fit_client.download("http://unused", "abcdef123456", self.folder.name)
        self.assertEqual(os.listdir(self.folder.name), [])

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

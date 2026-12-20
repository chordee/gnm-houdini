"""The Prediction tab of gnm_head: sends a plate and the Houdini camera to the
GNM Prediction server (server/ in this repository) and reads the fitted head
back through the Files tab."""

import json
import os
import pathlib
import re
import threading
import time
import uuid

import hou
import requests

import gnm_camera

CAMERA_OWNER = "gnm_fit_head"
VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
# Values that add to the file's head and pull it off the plate.
GENERATORS = (
    ("strength", "Identity Strength"),
    ("exp_strength", "Exp Strength"),
    ("semantic_strength", "Identity Semantic Strength"),
    ("semantic_expression_strength", "Expression Semantic Strength"),
)


def plate_frames(node):
    """Returns the plate's files and the Houdini frame of each plate frame.

    Plate frame 0 is at the first frame of Frame Range. A photo uses only that
    frame; a video or an image sequence covers the whole range.
    """
    pattern = node.parm("fit_plate").unexpandedString()
    if not pattern:
        raise ValueError("Choose a plate: a photo, a video, or an image sequence.")
    start, end = node.evalParmTuple("fit_range")
    if end < start:
        raise ValueError(f"Frame Range ends at {end}, before it starts at {start}.")
    frames = list(range(start, end + 1))
    if pathlib.PurePath(pattern).suffix.lower() in VIDEO_SUFFIXES:
        paths = [hou.text.expandString(pattern)]
    else:
        paths = [hou.text.expandStringAtFrame(pattern, frame) for frame in frames]
        if len(set(paths)) == 1:
            paths, frames = paths[:1], frames[:1]
    missing = [path for path in paths if not os.path.isfile(path)]
    if missing:
        raise ValueError(f"{len(missing)} plate file(s) not found, such as {missing[0]}.")
    return paths, frames


def fit_request(node, frames):
    """The JSON request for the server: the frame count and, when a camera is
    set, the camera at each Houdini frame in OpenCV's convention."""
    request = {"frames": len(frames), "force": bool(node.evalParm("fit_force")),
               "accurate_tracking": bool(node.evalParm("fit_accurate"))}
    path = node.evalParm("fit_camera")
    if path:
        camera = node.node(path)
        if camera is None:
            raise ValueError(f"Camera {path} not found.")
        cameras = [gnm_camera.opencv_camera(camera, frame) for frame in frames]
        request.update(
            image_size=[int(size) for size in cameras[0]["image_size"]],
            intrinsics=[c["intrinsics"].tolist() for c in cameras],
            world_to_camera=[c["world_to_camera"].tolist() for c in cameras])
    return request


def submit(url, paths, request):
    """Uploads the plate and returns the job id."""
    handles = [open(path, "rb") for path in paths]
    try:
        files = [("plate", (os.path.basename(path), handle))
                 for path, handle in zip(paths, handles)]
        response = requests.post(
            f"{url}/fit", files=files, data={"request": json.dumps(request)}, timeout=600)
    finally:
        for handle in handles:
            handle.close()
    if response.status_code == 422:
        raise ValueError(response.json()["detail"])
    response.raise_for_status()
    return response.json()["job_id"]


def wait(url, job_id, keep_waiting, interval=2.0):
    """Polls the job until it ends and returns its status, or returns None
    once `keep_waiting(status)` returns False."""
    while True:
        response = requests.get(f"{url}/jobs/{job_id}", timeout=30)
        response.raise_for_status()
        status = response.json()
        if status["status"] not in ("queued", "running"):
            return status
        if not keep_waiting(status):
            return None
        time.sleep(interval)


def download(url, job_id, folder):
    """Saves the job's result in `folder` and returns its file name."""
    os.makedirs(folder, exist_ok=True)
    name = f"gnm_fit_{job_id[:8]}.npz"
    with requests.get(f"{url}/jobs/{job_id}/download", timeout=600, stream=True) as response:
        response.raise_for_status()
        with open(os.path.join(folder, name), "wb") as handle:
            for chunk in response.iter_content(chunk_size=1 << 20):
                handle.write(chunk)
    return name


def apply_result(node, path, start):
    """Points GNM File at the result, at `start`, and zeroes what would add to
    it. Returns the labels of what was zeroed or cleared. One undo step."""
    changed = []
    with hou.undos.group("GNM Fit"):
        node.parm("gnm_file").set(path)
        node.parm("gnm_file_start").set(start)
        for name, label in GENERATORS:
            if node.evalParm(name):
                node.parm(name).set(0.0)
                changed.append(label)
        if node.evalParm("openxr_file"):
            node.parm("openxr_file").set("")
            changed.append("OpenXR File")
    return changed


def estimated_camera(node, focal_length, image_size, plate):
    """Builds, or updates, the camera a fit without one assumed: at the origin
    of the head's object, looking down -z, with the plate's resolution and the
    fitted focal length in pixels. Returns the camera."""
    width, height = image_size
    head_object = node.creator()
    network = head_object.parent()
    # The camera records its head in user data. Its name is only a label, so
    # a taken name or a similar path does not lead to another head's camera.
    camera = next((child for child in network.children()
                   if child.type().name() == "cam"
                   and child.userData(CAMERA_OWNER) == node.path()), None)
    if camera is None:
        camera = network.createNode("cam", f"{head_object.name()}_{node.name()}_fit_camera")
        camera.setUserData(CAMERA_OWNER, node.path())
    camera.setFirstInput(head_object)
    camera.moveToGoodPosition()
    for parm in ("tx", "ty", "tz", "rx", "ry", "rz", "winx", "winy"):
        camera.parm(parm).deleteAllKeyframes()
        camera.parm(parm).set(0.0)
    camera.parmTuple("res").set((width, height))
    camera.parm("aspect").set(1.0)
    camera.parm("winsizex").set(1.0)
    camera.parm("winsizey").set(1.0)
    camera.parm("projection").set("perspective")
    # Houdini projects with focal / aperture, so only their ratio matters.
    camera.parm("focal").deleteAllKeyframes()
    camera.parm("focal").set(focal_length * camera.evalParm("aperture") / width)
    camera.parm("vm_background").set(plate)
    return camera


def plate_path(plate, hip):
    """The camera background for a plate chosen while $HIP was `hip`. It keeps
    $HIP while that is unchanged, and otherwise names the folder the plate
    was read from, leaving frame variables such as $F4 in place."""
    if hou.text.expandString("$HIP") == hip:
        return plate
    return re.sub(r"\$\{HIP\}|\$HIP(?![A-Za-z0-9_])", lambda match: hip, plate)


def _note(node, name, value):
    """Sets Status or the hidden job id. They record progress, not edits, so
    they stay out of the undo history."""
    with hou.undos.disabler():
        node.parm(name).set(value)


def _server(node):
    return node.evalParm("fit_server").rstrip("/")


def _message(text, error=False):
    severity = hou.severityType.Error if error else hou.severityType.Message
    hou.ui.displayMessage(text, severity=severity, title="GNM Fit")


def result_path(folder, expanded_folder, name):
    """The path GNM File gets for a result written to `expanded_folder`. It
    keeps `folder`, such as $HIP/gnm_fit, while that still expands to where
    the file is, which is not so once the scene is saved elsewhere."""
    if hou.text.expandString(folder) == expanded_folder:
        return f"{folder}/{name}"
    return f"{expanded_folder}/{name}"


def fit(node):
    """The Fit button: reads the plate and camera here, then sends and follows
    the job on a thread, so a large upload does not hold up Houdini."""
    try:
        paths, frames = plate_frames(node)
        request = fit_request(node, frames)
    except ValueError as exc:
        _note(node, "fit_status", f"Error: {exc}")
        _message(str(exc), error=True)
        return
    # Holds fit_job until the server names the job. Cancel or a newer Fit
    # replaces it, and the thread then cancels what it sent.
    plate = node.parm("fit_plate").unexpandedString() if "intrinsics" not in request else None
    ticket = f"sending-{uuid.uuid4().hex[:8]}"
    _note(node, "fit_job", ticket)
    _note(node, "fit_status", f"Sending {len(paths)} file(s)")
    folder = node.parm("fit_output").unexpandedString().rstrip("/")
    threading.Thread(
        target=_follow,
        args=(node, _server(node), ticket, paths, request, frames[0], plate,
              hou.text.expandString("$HIP"), folder, hou.text.expandString(folder)),
        daemon=True).start()


def _follow(node, url, ticket, paths, request, start, plate, hip, folder, expanded_folder):
    # HOM is not thread-safe, so every node access runs on the main thread.
    import hdefereval

    def on_main(function, *args):
        return hdefereval.executeInMainThreadWithResult(function, *args)

    owner = [ticket]

    def current():
        return node.evalParm("fit_job") == owner[0]

    def report(text):
        if current():
            _note(node, "fit_status", text)

    def fail(text):
        if current():
            _note(node, "fit_status", f"Error: {text}")
            _note(node, "fit_job", "")
            hdefereval.executeDeferred(_message, text, True)

    def claim(job_id):
        if not current():
            return False
        _note(node, "fit_job", job_id)
        owner[0] = job_id
        return True

    def keep_waiting(status):
        on_main(report, f"{status['status'].capitalize()}, {status['elapsed']:.0f} s")
        return on_main(current)

    try:
        job_id = submit(url, paths, request)
        if not on_main(claim, job_id):
            _cancel_on_server(url, job_id)
            return
        status = wait(url, job_id, keep_waiting)
        if status is None or not on_main(current):
            return
        if status["status"] != "done":
            on_main(fail if status["status"] == "failed" else report,
                    status.get("error") or status["status"].capitalize())
            return
        name = download(url, job_id, expanded_folder)
    except Exception as exc:  # the thread must report, whatever went wrong
        on_main(fail, str(exc))
        return

    def finish():
        if not current():  # cancelled, or a newer Fit, while downloading
            return None
        with hou.undos.group("GNM Fit"):
            changed = apply_result(node, result_path(folder, expanded_folder, name), start)
            camera = None
            if plate is not None:
                camera = estimated_camera(node, status["focal_length"], status["image_size"],
                                          plate_path(plate, hip))
        _note(node, "fit_job", "")
        cached = " (cached)" if status.get("cached") else ""
        _note(node, "fit_status", f"Done, {status['elapsed']:.0f} s{cached}")
        text = f"Fitted {status['frames']} frame(s) into GNM File."
        if changed:
            text += "\n\nSet to 0 or cleared, since they add to the fit: " + ", ".join(changed) + "."
        if camera is not None:
            text += (f"\n\nWith no camera set, the fit assumed {camera.path()}, focal length"
                     f" {camera.evalParm('focal'):.1f} mm. Look through it to check the fit.")
        return text

    try:
        text = on_main(finish)
    except Exception as exc:  # the thread must report, whatever went wrong
        on_main(fail, str(exc))
        return
    if text:
        hdefereval.executeDeferred(_message, text)


def _cancel_on_server(url, job_id):
    try:
        requests.post(f"{url}/jobs/{job_id}/cancel", timeout=30)
    except requests.RequestException as exc:
        import hdefereval
        hdefereval.executeDeferred(_message, f"The server did not take the cancel: {exc}", True)


def cancel(node):
    """The Cancel button. A job still being sent is cancelled by its thread
    once the server names it."""
    job_id = node.evalParm("fit_job")
    if not job_id:
        return
    _note(node, "fit_job", "")
    _note(node, "fit_status", "Cancelled")
    if not job_id.startswith("sending-"):
        threading.Thread(
            target=_cancel_on_server, args=(_server(node), job_id), daemon=True).start()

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
import numpy as np
import requests

import gnm_camera

# The estimated camera records its head's path and a token kept on the head.
# Both must match, so a renamed, copied, or replacement head gets a new camera.
# The head's hidden fit_estimated_camera parameter names the camera, and Houdini
# keeps it right when the camera is renamed. A copy of the camera has the same
# records, but the parameter does not name it.
CAMERA_OWNER = "gnm_fit_head"
CAMERA_TOKEN = "gnm_fit_token"
UNDO_LABEL = "GNM Fit"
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
    # The head is built in its object's space, so the fit must see the camera
    # from there too. An estimated camera is a child of that object.
    head_object = node.creator()
    object_transforms = [object_to_world(head_object, frame) for frame in frames]
    path = node.evalParm("fit_camera")
    if path:
        camera = node.node(path)
        if camera is None:
            raise ValueError(f"Camera {path} not found.")
        cameras = [gnm_camera.opencv_camera(camera, frame) for frame in frames]
        request.update(
            image_size=[int(size) for size in cameras[0]["image_size"]],
            intrinsics=[c["intrinsics"].tolist() for c in cameras],
            world_to_camera=[(c["world_to_camera"] @ transform).tolist()
                             for c, transform in zip(cameras, object_transforms)])
    return request


def object_to_world(obj, frame):
    """The object's world transform at `frame`, for column vectors. Only a move
    and a turn are allowed: the fitted head has a fixed size in meters."""
    matrix = np.asarray(obj.worldTransformAtTime(hou.frameToTime(frame)).asTupleOfTuples()).T
    rotation = matrix[:3, :3]
    if (not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=1e-6)
            or np.linalg.det(rotation) < 0):
        raise ValueError(
            f"{obj.path()} is scaled, sheared, or mirrored at frame {frame}. The fitted head"
            " has a fixed size, so the head's object may only move and turn.")
    return matrix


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
    path = f"{folder}/{name}"  # as result_path builds it; os.path.join("D:", name) is drive-relative
    partial = path + ".partial"  # so a broken download leaves no file behind
    try:
        with requests.get(f"{url}/jobs/{job_id}/download", timeout=600, stream=True) as response:
            response.raise_for_status()
            with open(partial, "wb") as handle:
                for chunk in response.iter_content(chunk_size=1 << 20):
                    handle.write(chunk)
        os.replace(partial, path)
    finally:
        if os.path.exists(partial):
            os.remove(partial)
    return name


def _assign(parm, value):
    """Sets the parameter itself, as a constant. Its keys and expressions go
    first: a channel reference is an expression, and set() would follow it
    and change the source parameter instead."""
    parm.deleteAllKeyframes()
    parm.set(value)


def apply_fit(node, path, start, estimate=None):
    """Points GNM File at the result at `start` and zeroes what would add to
    it, on every frame. With `estimate`, the (focal lengths, image size,
    plate) of a fit without a camera, it also builds or updates the camera
    that fit assumed. It is one undo step, and undone again if any part
    fails. Returns the labels of what was zeroed or cleared, and the camera."""
    plan = [(node.parm("gnm_file"), path, None), (node.parm("gnm_file_start"), start, None)]
    for name, label in GENERATORS:
        parm = node.parm(name)
        if parm.keyframes() or parm.eval():
            plan.append((parm, 0.0, label))
    openxr = node.parm("openxr_file")
    if openxr.keyframes() or openxr.unexpandedString():
        plan.append((openxr, "", "OpenXR File"))
    locked = [parm.name() for parm, _, _ in plan if parm.isLocked()]
    if locked:
        raise ValueError(f"Fit cannot change locked parameters: {', '.join(locked)}.")
    try:
        with hou.undos.group(UNDO_LABEL):
            for parm, value, _ in plan:
                _assign(parm, value)
            camera = estimated_camera(node, *estimate) if estimate else None
    except Exception:
        if hou.undos.undoLabels()[:1] == (UNDO_LABEL,):
            hou.undos.performUndo()
        raise
    return [label for _, _, label in plan if label], camera


def file_adjustments(node):
    """Returns what the Files tab still changes in the fitted animation. Fit
    keeps these settings, so that a new fit does not lose them."""
    adjustments = []
    for name, label, unchanged in (("gnm_file_exp_strength", "Expression Strength", 1),
                                   ("gnm_file_smooth", "Smooth Frames", 0)):
        parm = node.parm(name)
        if parm.keyframes():
            adjustments.append(f"{label} (animated)")
        elif parm.eval() != unchanged:
            adjustments.append(f"{label} {parm.eval():g}")
    return adjustments


def reset_copied_head(node):
    """The asset's OnLoaded script. Houdini runs it when a scene opens and when
    a node is copied, and a copy has the original's job and camera token.

    A copy follows no job, so it must not cancel the original's. If another
    head has this token, this one is the copy and must not claim its camera.
    Heads in an opened scene keep theirs: scenes from before this script can
    hold fitted copies that share a token but have cameras of their own."""
    if hou.hipFile.isLoadingHipFile():
        return
    if node.evalParm("fit_job"):
        _note(node, "fit_job", "")
        _note(node, "fit_status", "")
    token = node.userData(CAMERA_TOKEN)
    if token and any(other != node and other.userData(CAMERA_TOKEN) == token
                     for other in node.type().instances()):
        node.destroyUserData(CAMERA_TOKEN)


def estimated_camera(node, focal_lengths, image_size, plate):
    """Builds, or updates, the camera a fit without one assumed: at the origin
    of the head's object, looking down -z, with the plate's resolution and the
    fitted focal lengths (fx, fy) in pixels. Returns the camera."""
    width, height = image_size
    focal_x, focal_y = focal_lengths
    head_object = node.creator()
    network = head_object.parent()
    token = node.userData(CAMERA_TOKEN)
    if token is None:
        token = uuid.uuid4().hex
        node.setUserData(CAMERA_TOKEN, token)
    # Older scenes do not name the camera, so look for its records.
    known = node.parm("fit_estimated_camera")
    candidates = (known.evalAsNode(),) if known.eval() else network.children()
    camera = next((child for child in candidates
                   if child is not None and child.type().name() == "cam"
                   and child.userData(CAMERA_OWNER) == node.path()
                   and child.userData(CAMERA_TOKEN) == token), None)
    if camera is None:
        camera = network.createNode("cam", f"{head_object.name()}_{node.name()}_fit_camera")
        camera.setUserData(CAMERA_OWNER, node.path())
        camera.setUserData(CAMERA_TOKEN, token)
    _assign(known, camera.path())
    camera.setFirstInput(head_object)
    camera.moveToGoodPosition()
    for parm in ("tx", "ty", "tz", "rx", "ry", "rz", "winx", "winy"):
        _assign(camera.parm(parm), 0.0)
    # These would turn or move the camera whatever its transform is.
    for parm in ("lookatpath", "pathobjpath"):
        _assign(camera.parm(parm), "")
    _assign(camera.parm("constraints_on"), 0)
    camera.setPreTransform(hou.hmath.identityTransform())
    aperture = camera.parm("aperture").parmTemplate().defaultValue()[0]
    for parm, value in (("sx", 1.0), ("sy", 1.0), ("sz", 1.0), ("scale", 1.0),
                        ("resx", width), ("resy", height), ("winsizex", 1.0),
                        ("winsizey", 1.0), ("aspect", focal_y / focal_x),
                        ("aperture", aperture)):
        _assign(camera.parm(parm), value)
    _assign(camera.parm("projection"), "perspective")
    # Houdini projects with focal / aperture, so only their ratio matters.
    _assign(camera.parm("focal"), focal_x * aperture / width)
    _assign(camera.parm("vm_background"), plate)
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
        _assign(node.parm(name), value)


def _server(node):
    return node.evalParm("fit_server").rstrip("/")


def _message(text, error=False):
    severity = hou.severityType.Error if error else hou.severityType.Message
    hou.ui.displayMessage(text, severity=severity, title="GNM Fit")


def result_path(folder, expanded_folder, name):
    """The path GNM File gets for a result written to `expanded_folder`. It
    keeps `folder`, such as $HIP/gnm_fit, while that expands to where the
    file is. It does not once the scene is saved elsewhere."""
    if hou.text.expandString(folder) == expanded_folder:
        return f"{folder}/{name}"
    return f"{expanded_folder}/{name}"


def fit(node):
    """The Fit button: reads the plate and camera here, then sends and follows
    the job on a thread, so a large upload does not hold up Houdini."""
    try:
        url = _server(node)
        folder = node.parm("fit_output").unexpandedString()
        folder = folder.rstrip("/\\") or folder
        expanded_folder = hou.text.expandString(folder)
        if node.parm("fit_output").isTimeDependent():
            folder = expanded_folder  # the file stays where this frame puts it
        if not url:
            raise ValueError("Set Server to the GNM Prediction server.")
        if not expanded_folder:
            raise ValueError("Set Download Folder, where the fit is saved.")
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
    threading.Thread(
        target=_follow,
        args=(node, url, ticket, paths, request, frames[0], plate,
              hou.text.expandString("$HIP"), folder, expanded_folder),
        daemon=True).start()


def _follow(node, url, ticket, paths, request, start, plate, hip, folder, expanded_folder):
    # HOM is not thread-safe, so every node access runs on the main thread.
    import hdefereval

    def on_main(function, *args):
        return hdefereval.executeInMainThreadWithResult(function, *args)

    owner = [ticket]

    def current():
        try:
            return node.evalParm("fit_job") == owner[0]
        except hou.ObjectWasDeleted:  # the node was deleted, or another scene opened
            return False

    def report(text):
        if current():
            _note(node, "fit_status", text)

    def fail(text):
        if current():
            _note(node, "fit_status", f"Error: {text}")
            _note(node, "fit_job", "")
            hdefereval.executeDeferred(_message, text, True)

    def release():
        if current():
            _note(node, "fit_job", "")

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
        if status is None:  # Cancel, a newer Fit, or the node is gone
            _cancel_on_server(url, job_id)
            return
        if not on_main(current):
            return
        if status["status"] == "failed":
            on_main(fail, status.get("error") or "The fit failed.")
            return
        if status["status"] != "done":  # cancelled on the server
            on_main(report, status["status"].capitalize())
            on_main(release)
            return
        name = download(url, job_id, expanded_folder)
    except Exception as exc:  # the thread must report, whatever went wrong
        on_main(fail, str(exc))
        return

    def finish():
        if not current():  # cancelled, or a newer Fit, while downloading
            return None
        estimate = None
        if plate is not None:
            estimate = (status["focal_length"], status["image_size"], plate_path(plate, hip))
        changed, camera = apply_fit(
            node, result_path(folder, expanded_folder, name), start, estimate)
        _note(node, "fit_job", "")
        cached = " (cached)" if status.get("cached") else ""
        _note(node, "fit_status", f"Done, {status['elapsed']:.0f} s{cached}")
        text = f"Fitted {status['frames']} frame(s) into GNM File."
        if changed:
            text += "\n\nSet to 0 or cleared, since they add to the fit: " + ", ".join(changed) + "."
        adjustments = file_adjustments(node)
        if adjustments:
            text += ("\n\nStill applied to the fit on the Files tab: "
                     + ", ".join(adjustments) + ".")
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

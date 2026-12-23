"""Houdini cameras in OpenCV's pinhole convention, which GNM Prediction uses."""

import hou
import numpy as np

# Houdini cameras look down -z with y up. OpenCV cameras look down +z with y
# down. Turning 180 degrees about x maps one onto the other, without a mirror.
HOUDINI_TO_OPENCV = np.diag([1.0, -1.0, -1.0, 1.0])


def opencv_camera(camera, frame):
    """Returns the camera at `frame` as OpenCV intrinsics and extrinsics.

    `intrinsics` is K (3, 3) in pixels, with the image origin at the top-left
    corner and y down. `world_to_camera` (4, 4) maps world points, as column
    vectors, into OpenCV camera space. `image_size` is (width, height).
    """
    missing = [name for name in ("projection", "resx", "resy", "focal", "aperture", "aspect",
                                 "winx", "winy", "winsizex", "winsizey")
               if camera.parm(name) is None]
    if missing:
        raise ValueError(f"{camera.path()} is not a camera: it has no {missing[0]} parameter.")

    def parm(name):
        return camera.parm(name).evalAtFrame(frame)

    if camera.parm("projection").evalAsStringAtFrame(frame) != "perspective":
        raise ValueError(f"{camera.path()}: only perspective cameras can be converted.")
    width, height = parm("resx"), parm("resy")
    # Houdini projects with focal / aperture and ignores Focal Units.
    zoom = parm("focal") / parm("aperture")
    fx = zoom * width / parm("winsizex")
    fy = zoom * width * parm("aspect") / parm("winsizey")
    cx = width / 2 - parm("winx") * width / parm("winsizex")
    cy = height / 2 + parm("winy") * height / parm("winsizey")
    intrinsics = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])

    # Houdini matrices use row vectors, so the transpose is the column form.
    # A camera's world transform carries no scale, even under a scaled parent.
    camera_to_world = np.asarray(
        camera.worldTransformAtTime(hou.frameToTime(frame)).asTupleOfTuples()).T
    rotation = camera_to_world[:3, :3]
    if np.linalg.det(rotation) < 0:
        raise ValueError(f"{camera.path()}: the camera's transform is a mirror image.")
    world_to_houdini_camera = np.eye(4)
    world_to_houdini_camera[:3, :3] = rotation.T
    world_to_houdini_camera[:3, 3] = -rotation.T @ camera_to_world[:3, 3]
    return {
        "intrinsics": intrinsics,
        "world_to_camera": HOUDINI_TO_OPENCV @ world_to_houdini_camera,
        "image_size": np.array([width, height]),
    }

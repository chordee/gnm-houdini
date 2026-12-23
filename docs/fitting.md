# Fitting a head to a plate

The **Prediction** tab on `gnm::gnm_head::1.0` fits the head mesh to a photo, a video, or an image sequence so it lines up with the face through the plate's camera. Fitting runs on the [Prediction server](../server/README.md), which must be running before you click **Fit**.

## Fit a plate

1. Set **Plate** to a photo, a video, or an image sequence such as `$HIP/plate/frame_$F4.jpg`. JPEG, PNG, TIFF, and BMP images work; EXR does not. Use an undistorted plate.
2. Set **Camera** to the camera that shot the plate, such as a matchmoved camera. The plate may be smaller or larger than the camera's resolution, such as a proxy, but it must not be cropped or stretched. A different aspect ratio is an error, but a crop that keeps the aspect ratio is not detected and gives a wrong fit. A small face in a small plate gives a less accurate fit. The camera may move between frames, but its focal length must stay fixed. Leave **Camera** empty to estimate a camera instead (see [Estimated camera](#estimated-camera)). Either way, the head's parent object may move and rotate, but must not scale, shear, or mirror.
3. Set **Frame Range**. Plate frame 0 sits at the first frame of **Frame Range**, and each subsequent frame maps to the next Houdini frame, matching the **Files** tab. A photo uses only the first frame. A video should match the scene frame rate.
4. Click **Fit**. **Status** tracks the job while Houdini stays responsive. Click **Cancel** to stop waiting. Cancel, a newer **Fit**, deleting the node, and opening another scene all cancel the running job on the server. **Fit** stops before sending anything when **Server** or **Download Folder** is empty.

## How results apply to the node

The server writes a GNM parameter file (see [File formats](file-formats.md)) into **Download Folder**, and **Fit** sets **GNM File** and **Start Frame** on the **Files** tab.

Five parameters would add to the fitted head and pull it off the plate, so **Fit** clears or zeroes them on every frame:

- **Identity Strength** (`strength`)
- **Exp Strength** (`exp_strength`)
- **Identity Semantic Strength** (`semantic_strength`)
- **Expression Semantic Strength** (`semantic_expression_strength`)
- **OpenXR File** (`openxr_file`)

**Fit** deletes keyframes and expressions on the parameters it changes and reports which ones it touched. It modifies only this node, even when a parameter references another parameter via a channel expression. One undo reverts every change. If any parameter **Fit** needs to change is locked, **Fit** leaves the node unchanged and reports which parameters are locked.

**Expression Strength** and **Smooth Frames** on the **Files** tab keep their values, so fitting again does not lose them. They also change a new fit, so the completion message names them when they are in use. See [Adjusting a GNM file](file-formats.md#adjusting-a-gnm-file).

## Estimated camera

When **Camera** is empty, the fit assumes a camera at the origin of the head's parent object, looking down `-z`, and estimates its horizontal and vertical focal lengths.

After the fit finishes, Houdini creates a camera named `<object>_<node>_fit_camera` next to the head's object and parents it to that object. It sets:

- the plate's resolution
- the estimated focal length
- a pixel aspect ratio of fy / fx, from the two estimated focal lengths
- the plate as the camera background

Look through that camera to inspect the alignment. Fitting the same head again updates that camera even if you rename it, and resets its transform and lens, including any keyframes, Look At, or constraints you added there. To keep such changes, make them on a copy of the camera: the next fit leaves copies alone. Renaming or copying the head, or replacing it with a new node at the same path, creates a new camera and leaves the old one untouched. One undo reverts the fit and its camera together, deleting a newly created camera or restoring the previous settings of an updated one.

## Video tracking and caching

For video plates, the server finds and tracks the face with a small landmark model (`edge_xxs`) and runs the fit with the large model (`ViT-L`). If a shot loses tracking due to fast motion, occlusion, or extreme head turns, enable **Accurate Tracking** to track with the large model throughout. It takes several times longer.

The server caches completed results. Pressing **Fit** again with the same plate, camera, range, and **Accurate Tracking** setting returns immediately from the cache. Enable **Fit Again** to force a fresh fit.

# File formats

The **Files** tab on `gnm::gnm_head::1.0` reads two file formats so external tools, such as a fitting tool or an Android XR face-tracking recording, can drive the head. Neither GNM nor OpenXR defines a file format, so these formats are specific to this project. They follow GNM's array names and the OpenXR parameter names.

## How file values combine with the tabs

Values from a file add to the other tabs, the same way the seed and the sliders add together:

- `identity` and `expression` add to the **Identity** and **Expression** tabs. Set **Strength** to `0` to see only the file.
- OpenXR weights add to the **Face Shapes** tab.
- The file's pose applies first, and the **Pose** tab rotates each joint further. Translations add.

**Start Frame** sets the frame where the file's first sample plays. Each frame picks the nearest sample without interpolation. Before the first sample and after the last one, the head holds that sample. The node reloads a file when it changes on disk.

## Adjusting a GNM file

Two parameters change the animation read from **GNM File** before the other tabs add to it:

- **Expression Strength** scales the file's expression. `1` keeps it as it is, and `0` removes it. Pose and position are not scaled.
- **Smooth Frames** removes jitter from the expression, rotations, and translation. It averages each frame with that many frames on each side, and the nearest frames count most. `0` turns it off. Near the ends of the clip the range shrinks, so the first and last frames stay as they are.

Start with a **Smooth Frames** of 1 or 2. A large value weakens blinks and fast mouth shapes, and lets a fitted head drift from the plate. Identity is never averaged.

## Sample files

Two sample files live in `examples/`:

- `examples/gnm_sample.npz` has 72 frames. The face moves from neutral to happy to surprise while the head turns and the eyes follow. Set **Strength** on the **Identity** tab to `0` to see the file's face.
- `examples/openxr_sample.json` spans 3 seconds at 30 fps. It blinks at 0.8 s and 2.4 s, opens the jaw from 1 s to 2 s, and smiles starting at 1.6 s.

Regenerate both files with:

```sh
hython examples/make_samples.py
```

## GNM parameters (`.npz`)

A NumPy archive that holds any subset of these arrays:

| Array | Shape | Meaning |
| :--- | :--- | :--- |
| `identity` | `(frames, 253)` or `(253,)` | Identity coefficients |
| `expression` | `(frames, 383)` or `(383,)` | Expression coefficients |
| `rotations` | `(frames, 4, 3)` or `(4, 3)` | Axis-angle joint rotations in radians for `neck`, `head`, `left_eye`, and `right_eye` |
| `translation` | `(frames, 3)` or `(3,)` | Root translation |
| `version` | text | Optional GNM version string, such as `4.0` (only major version `3` or `4` is accepted) |

Each row corresponds to one frame. An array without a frame axis, or with one row, applies to every frame (for example, one identity across a video). Every other array must share the same frame count. All numeric values must be finite, and unknown array names raise an error.

Example for saving a fitting result:

```python
import numpy as np

np.savez(
	"fit.npz",
	identity=prediction.identity,
	expression=prediction.expression,
	rotations=prediction.rotations,
	translation=prediction.translation,
	version="4.0",
)
```

## OpenXR weights (`.json`)

```json
{
	"fps": 30,
	"frames": [
		{"weights": {"jaw_drop": 0.4, "eyes_closed_l": 1.0}},
		{"time": 0.04, "weights": {"jaw_drop": 0.5}}
	]
}
```

- `weights` maps parameter names to finite numbers. The names are the 68 `XR_ANDROID_face_tracking` parameters in GNM's spelling (matching the **Face Shapes** tab), such as `jaw_drop` and `eyes_closed_l`. Missing names default to `0`. Unknown names raise an error.
- `time` is optional and measured in seconds. A frame without `time` sits at `index / fps`, so `fps` is required only when some frame omits `time`. Times are measured relative to the first frame, so recordings with absolute timestamps work. Frame times must strictly increase.
- The recording's frame rate can differ from the Houdini scene frame rate. The node matches frames by time.

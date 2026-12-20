# gnm-houdini

A personal research and development project that brings [GNM Head](https://github.com/google/GNM) — Google's high-fidelity statistical 3D model of the human head — into SideFX Houdini as a digital asset (HDA), generating parametric head meshes directly inside a SOP network.

> **Scope:** This project is built and tested for personal use. It is shared openly in case others find it useful, but it comes with no guarantees of stability or completeness. Contributions and issues are welcome.

---

## What is GNM?

[GNM](https://github.com/google/GNM) (Generative aNthropometric Model, pronounced like *genome*) is a family of parametric statistical human models developed by Google. Its first open-source release, **GNM Head**, is a 3D morphable model of the human head offering fine-grained, disentangled control over identity, expression, and head pose, including internal anatomy such as eyeballs, teeth, and tongue. It ships with NumPy, JAX, PyTorch, and TensorFlow backends; this project uses the NumPy backend only.

---

## What this project does

- **`gnm::gnm_head::1.0` HDA** — a SOP node that generates a head mesh (17,821 points / 17,662 quads) from the GNM Head model, with full parameter control over identity, expression, and pose, semantic sampling by gender, ethnicity, or named expression, 68 named face shapes such as Jaw Drop (see Usage), and seam-correct per-corner UVs in a UDIM layout (a `uv` vertex attribute, see UV layout) ready for texturing.
- **`houdini/python/gnm_hda.py`** — core logic: cached model load, seed-to-identity mapping, semantic sampling, mesh generation, geometry write. Uses Houdini's bundled numpy; no TensorFlow on the generation path. A single cook takes on the order of tens of milliseconds.
- **`houdini/packages/GNM.json`** — a Houdini package that sets `PYTHONPATH` and auto-discovers the HDA.
- **`scripts/build_hda.py`** — reproducible HDA build script.
- **`tests/test_gnm_hda.py`** — unit tests runnable under hython.
- **`server/`** — a GNM Prediction server in Docker, which fits heads to photos and videos through known Houdini cameras. The HDA's Prediction tab sends it plates through `houdini/python/gnm_fit_client.py` (see Fitting a head to a plate).

GNM itself is an external, read-only dependency: this repository contains no model code or data, and imports GNM from a separate clone via `PYTHONPATH`.

---

## Possible use cases

- Procedural head generation — scatter seeds to produce varied background or crowd heads
- Base mesh supply — generate a clean, consistent-topology head as a starting point for sculpting or lookdev
- Research and pipeline testing — evaluate GNM Head output inside a real DCC environment

---

## Current limitations

- **Numbered sliders** — identity/expression components are statistical
  basis coefficients with no semantic labels (this is inherent to the model
  data); sliders are numbered per group, with low numbers making the biggest
  changes. The exception is Tongue component 0 (`tongue_mean` in GNM), which is
  the tongue's average offset. Components 1 to 31 are the numbered ones.
- **No textures or materials** — the mesh carries UVs, but no material or texture is wired in (GNM ships one modeling reference image, not a skin texture)
- **One semantic label at a time** — no weighted blending of multiple labels yet.
- **External GNM clone required** — neither GNM's code nor its model data is bundled; you need your own GNM checkout, two environment variables, and network access for the first model downloads (see below)

---

## Requirements

- Houdini 22 — tested with 22.0.429 (bundled Python 3.13, numpy 2.3). Houdini 21 does not work: GNM needs Python 3.12 or newer, and Houdini 21 bundles 3.11.
- A clone of GNM: https://github.com/google/GNM — tested with commit `90ba15b` (2026-12-19). The oldest commit that works is `029b771` (2026-12-17), the first with GNM Head v4.

The commands below call `hython`, Houdini's bundled Python interpreter. It lives
in Houdini's `bin/` directory — either add that directory to your `PATH` or
replace `hython` with its full path.

## Installation

1. Clone this repository and make sure you have a GNM clone.

2. Use Houdini's hython to install the pure-Python dependencies into a local
   `deps/` directory (run from the repository root):

   ```
   hython -m pip install --target=./deps etils absl-py immutabledict jaxtyping typing_extensions
   ```

   (numpy is provided by Houdini, so it is not installed. The core generation
   path does not require TensorFlow.)

3. Set two environment variables (pointing at your actual paths):

   - `GNM_HOUDINI` = the root of this repository
   - `GNM_REPO` = your GNM clone

4. Let Houdini load this repository's package by making
   `houdini/packages/GNM.json` discoverable. The simplest way is to set
   `HOUDINI_PACKAGE_DIR` to `$GNM_HOUDINI/houdini/packages`, or copy that JSON
   into the `packages/` folder of your Houdini user preferences directory
   (e.g. `$HOME/houdiniX.Y/packages/`).

5. Download the model data. The main model is about 53 MB. The face shapes
   are in a second file of about 33 MB:

   ```
   hython -c "import gnm_hda; gnm_hda.get_model(); gnm_hda.face_shape_basis()"
   ```

   If you skip this step, the first cook downloads the main model, and the
   first use of a face shape downloads the second file. GNM caches them as
   `v4_0/gnm_head.npz` and `v4_0/gnm_openxr_head.npz` in `GNM_CACHE_DIR` if
   that variable is set, otherwise in `$XDG_CACHE_HOME/gnm/models` or
   `~/.cache/gnm/models`. For a machine without network access, copy the files
   to the same location there.

## Usage

Launch Houdini and create a `GNM Head` node in a SOP context. Parameters are
grouped in six tabs:

- **Identity** — `Seed`/`Strength` pick a random base face (0 = the average
  face). The Head and Teeth component lists plus three Eyeball sliders add
  per-component offsets on top of the base: set a list's count to expose that
  many components (entry N always controls component N; low-numbered
  components make the biggest changes). Each entry's toggle mutes that
  component without losing its value or animation keys. `Gender`,
  `Ethnicity`, and `Semantic Seed` pick a semantic identity (see below);
  `Semantic Strength` blends it in on top of the seed base, same as
  `Strength` does for the random base — both sources and the slider
  offsets sum together.
- **Expression** — same pattern: `Exp Seed`/`Exp Strength` (default 0 =
  neutral) plus per-region component lists (Left/Right Eye, Lower Face,
  Tongue) and an Iris slider. `Expression Label` and `Semantic Seed` pick
  a named expression (e.g. Happy, Surprise) the same way, blended in via
  `Semantic Strength`.
- **Face Shapes** — 68 named movements, such as `Jaw Drop` and `Eyes Closed
  L`, from 0 to 1. They are added on top of the Expression tab and follow the
  Pose tab. `L` and `R` are the character's own left and right. `T` and `B`
  are top and bottom. The `Eyes Look` shapes move only the eyelids, so turn
  the eyeballs on the Pose tab.
- **Pose** — axis-angle rotations in degrees for the neck, head, and each
  eyeball, plus a global translation.
- **Files** — read GNM parameters and OpenXR face-tracking weights from files
  (see Reading parameters from files).
- **Prediction** — fit a head to a photo or video through a Houdini camera,
  with the Prediction server (see Fitting a head to a plate).

### Getting started with semantic sampling

1. On the Identity tab, set `Strength` to 0. Otherwise the random base face
   is added to the sampled face and can hide the `Gender` and `Ethnicity`
   you pick.
2. Raise `Semantic Strength` from 0 to 1.
3. Pick a `Gender` and `Ethnicity`, then change `Semantic Seed` to see
   different faces with the same labels.
4. For an expression, raise `Semantic Strength` on the Expression tab and
   pick an `Expression Label`.

The node samples on every cook, so you can animate all of these parameters.

### Reading parameters from files

The Files tab reads two kinds of file, so parameters made by another tool can
drive the head, such as a fitting tool or an Android XR face-tracking
recording. Neither GNM nor OpenXR defines a file format, so these formats are
this project's own. They follow GNM's array names and the OpenXR parameter
names.

Values from a file add to the other tabs, the same way the seed and the
sliders add up:

- `identity` and `expression` add to the Identity and Expression tabs. Set
  `Strength` to 0 to see only the file.
- OpenXR weights add to the Face Shapes tab.
- The file's pose comes first, and the Pose tab rotates each joint further.
  Translations add.

`Start Frame` is the frame where a file's first sample plays. Each frame uses
the nearest sample, without interpolation. Before the first sample and after
the last one, the head holds that sample. The node reads a file again when it
changes on disk.

To try it, load the sample files in `examples/`:

- `gnm_sample.npz` — 72 frames. A face goes from neutral to happy to
  surprise while the head turns and the eyes follow. Set `Strength` on the
  Identity tab to 0 to see the file's face.
- `openxr_sample.json` — 3 seconds at 30 fps: blinks at 0.8 and 2.4 seconds,
  the jaw opens from 1 to 2 seconds, and a smile starts at 1.6 seconds.

`examples/make_samples.py` writes both files.

**GNM parameters (`.npz`).** A NumPy archive with any of these arrays:

| Array | Shape | Meaning |
| :--- | :--- | :--- |
| `identity` | (frames, 253) or (253,) | Identity coefficients |
| `expression` | (frames, 383) or (383,) | Expression coefficients |
| `rotations` | (frames, 4, 3) or (4, 3) | Axis-angle joint rotations in radians, for the neck, head, left eye, and right eye |
| `translation` | (frames, 3) or (3,) | Root translation |
| `version` | text | Optional GNM version, such as `4.0` |

The file has one row per frame. An array without the frames axis, or with a
single row, applies to every frame, for example one identity for a whole
video. The other arrays must have the same number of rows. Values must be
finite, and any other array name is an error. For
example, to save the parameters of a GNM Prediction result:

```python
import numpy as np

np.savez("fit.npz", identity=prediction.identity, expression=prediction.expression,
         rotations=prediction.rotations, translation=prediction.translation,
         version="4.0")
```

**OpenXR weights (`.json`).**

```json
{
  "fps": 30,
  "frames": [
    {"weights": {"jaw_drop": 0.4, "eyes_closed_l": 1.0}},
    {"time": 0.04, "weights": {"jaw_drop": 0.5}}
  ]
}
```

- `weights` maps names to values. The names are the 68
  `XR_ANDROID_face_tracking` parameters in GNM's spelling, the same as the
  Face Shapes tab: `jaw_drop`, `eyes_closed_l`, and so on. A missing name is 0,
  and an unknown name is an error.
- `time` is optional, in seconds. A frame without it is at its index divided
  by `fps`, so `fps` is required only when some frame has no `time`. Times
  count from the first frame, so recordings with absolute timestamps also
  work. Times must increase.
- The frame rate may differ from the scene's. The node places frames by time.

### Fitting a head to a plate

The Prediction tab fits the head to a plate, a photo or a video, so that seen
through the plate's camera it lines up with the face in it. The fitting runs
on the [Prediction server](#prediction-server), which has to be running.

1. Set `Plate` to a photo, a video, or an image sequence such as
   `$HIP/plate/frame_$F4.jpg`. JPEG, PNG, TIFF, and BMP work; EXR does not
   yet. The plate should be undistorted.
2. Set `Camera` to the camera that shot it, such as a matchmoved camera. Its
   resolution must be the plate's. The camera may move, but its focal length
   must not change. The head's object may move and turn too, but not scale.
   Leave `Camera` empty to have one estimated (see below).
3. Set `Frame Range`. The plate's first frame is at the range's first frame,
   and each later frame is the next Houdini frame, as in the Files tab. A
   photo uses only the first frame. A video should be at the scene's frame
   rate.
4. Press `Fit`. `Status` follows the job, and Houdini stays usable meanwhile.
   `Cancel` stops waiting.

The result is saved in `Download Folder` and fills in GNM File and its Start
Frame on the Files tab. Identity Strength, Exp Strength, both Semantic
Strengths, and the OpenXR file would add to the fitted head and pull it off the
plate, so Fit sets them to 0 or clears them on every frame, removing any keys
or expressions, and says which. It changes only this node, even where one of
them references another parameter. One undo puts them back. If a parameter Fit
would change is locked, Fit changes nothing and says which.

Without a camera, the fit assumes one at the origin of the head's object,
looking down -z, and estimates only its focal lengths, horizontal and
vertical. Fit then builds that
camera next to the head's object, as `<object>_<node>_fit_camera`, parented to
the object, with the plate's resolution, the estimated focal length, a pixel
aspect ratio for the vertical one, and the plate as its background. Look through it to check the fit. Fitting the same head again
updates the camera it built, even if the camera has been renamed. A head that
has been renamed or copied, or a new head at the same path, builds a new camera
and leaves the old one as it was. One undo reverts the fit along with its camera: it removes a camera the
fit built, or restores the settings of one it updated.

For a video, the face is found and followed with a small landmark model, and
the fit itself uses the large one. If the fit loses the face or slips in a
hard shot, with fast motion, occlusion, or a face turned far away, turn on
`Accurate Tracking`. It follows the face with the large model throughout, as
GNM's own example does, and takes several times longer.

The server keeps results, so pressing Fit again with the same plate, camera,
and range returns at once. `Fit Again` fits anew.

### UV layout

Each part of the head has its own UDIM tile:

| Tile | Part |
| :--- | :--- |
| 1001 | Skin |
| 1002 | Left eye interior: sclera, iris, and pupil |
| 1003 | Left eye exterior: cornea |
| 1004 | Right eye interior |
| 1005 | Right eye exterior |
| 1006 | Upper and lower teeth and gums |
| 1007 | Tongue |

Name the textures by tile, such as `face.1001.png`, and load them as
`face.<UDIM>.png`.

### Opening scenes from earlier versions

The head used to be triangles, with the UVs of all parts stacked in one 0–1
tile. The points and their order are the same, but primitive numbers are not,
so check primitive groups downstream. To get the old layout back:

- For stacked UVs, run `v@uv.x = frac(v@uv.x);` in an Attribute Wrangle set to
  run over vertices.
- For the same triangles, run this in an Attribute Wrangle set to run over
  primitives:

  ```c
  int v[] = primvertices(0, @primnum);
  for (int k = 1; k < 3; k++) {
      int tri = addprim(0, "poly");
      int corners[] = array(0, k, k + 1);
      foreach (int i; corners) {
          vector uv = vertex(0, "uv", v[i]);
          int vtx = addvertex(0, tri, vertexpoint(0, v[i]));
          setvertexattrib(0, "uv", -1, vtx, uv);
      }
  }
  removeprim(0, @primnum, 0);
  ```

  Do not use a Divide SOP if the topology must stay fixed. It picks each
  diagonal from the shape of the face, so triangles can change during an
  animation.


Houdini also warns that it skipped `server_url`, `sample_identity`,
`semantic_identity_json`, `sample_expression`, and `semantic_expression_json`
in scenes from the version that had Sample buttons. These parameters no
longer exist. The node now samples from its current
labels and seeds whenever `Semantic Strength` is not 0. A face therefore
changes only if you edited those parameters after you last pressed a Sample
button, or if you raised `Semantic Strength` without ever pressing one.

## Development

Rebuild the HDA (run from the repository root; needs the same environment as Installation, since the build reads group sizes from the model):

```sh
hython scripts/build_hda.py houdini/otls/gnm.gnm_head.1.0.hda
```

Verify the built HDA end-to-end (needs the package env from Installation):

```sh
hython scripts/verify_hda.py
```

Run the tests:

```
hython -m unittest discover -s tests -v
```

### Prediction server

`server/` holds a server for [GNM Prediction](https://github.com/google/GNM/tree/main/gnm/prediction), which fits GNM Head to a photo or a video. It runs in Docker, outside Houdini, because Prediction needs TensorFlow Lite, JAX, and CUDA. The HDA's Prediction tab is its client, see [Fitting a head to a plate](#fitting-a-head-to-a-plate). It can run on another machine, since the plate goes over HTTP.

It needs Docker with NVIDIA GPU support. The image is about 5 GB, and the models, about 3.4 GB, download into a volume on first start.

```sh
cd server
docker compose up -d --build       # the first start takes a few minutes
curl http://localhost:8002/health  # answers once the models are loaded
```

`docker compose -f docker-compose.yaml -f docker-compose.mock.yaml up -d --build` starts it without models or a GPU, and without NVIDIA's container runtime. It then returns neutral parameters, one row per frame.

| Endpoint | |
| :--- | :--- |
| `POST /fit` | Multipart. `plate`: one photo, one video, or an image sequence, one file per frame, in order. `request`: JSON, below. Returns a job. |
| `GET /jobs/{id}` | `queued`, `running`, `done`, `failed`, or `cancelled`, with the plate's `image_size` and the fitted `focal_length` as `[fx, fy]` in pixels. |
| `POST /jobs/{id}/cancel` | A running fit cannot be stopped. It finishes and is cached for identical requests, but the cancelled job does not report it. |
| `GET /jobs/{id}/download` | The result: a GNM parameter file, as in [Reading parameters from files](#reading-parameters-from-files), one row per frame. |

The request holds the Houdini camera for each frame of the plate, as `houdini/python/gnm_camera.py` writes it with `opencv_camera(camera, frame)`:

```json
{"frames": 48,
 "image_size": [1920, 1080],
 "intrinsics": [[[fx, 0, cx], [0, fy, cy], [0, 0, 1]], ...],
 "world_to_camera": [[[...4 rows of 4...]], ...]}
```

- `accurate_tracking`, if true, follows a video's face with the large landmark model, as the Prediction tab's `Accurate Tracking` does.
- `frames`, if set, uses only the plate's first frames: a video can be longer than the range fitted.
- The head comes out in the camera's world, the Houdini scene, and lines up with the plate through that camera.
- The camera may move from frame to frame, but the intrinsics must be the same for every frame.
- `image_size` must be the plate's size in pixels.
- The plate should be undistorted, since the camera has no lens distortion.
- Without a camera, the request is `{}`. The camera is then a Houdini camera at the origin, and the focal length is fitted too.

Identical requests come from a cache; add `"force": true` to fit again.

Speed depends on the machine. A photo takes under a minute. A video takes a minute or two to start, then around ten seconds per frame, mostly landmark detection on the CPU. The container holds about 10 GB of memory while it runs.

Tests, from an environment with GNM Prediction, FastAPI, `python-multipart`, and `httpx` installed:

```sh
MOCK_MODE=1 python -m unittest discover -s server/tests -p test_server.py  # seconds
python -m unittest discover -s server/tests -p test_fit.py                 # needs a GPU; about 10 minutes
```

The HDA's client tests run under hython. Two of them need a running server and are skipped otherwise:

```sh
GNM_SERVER_URL=http://localhost:8002 hython -m unittest tests.test_gnm_fit_client
```

---

## License

This project (HDA, Python module, scripts) is released under the [MIT License](LICENSE).

GNM is subject to its own license — Apache License 2.0, permissive for both non-commercial and commercial use; see the [GNM repository](https://github.com/google/GNM) for details. This repository does not redistribute any GNM code, model data, or weights.

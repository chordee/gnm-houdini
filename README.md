# gnm-houdini

SideFX Houdini SOP digital assets that wrap [GNM](https://github.com/google/GNM), Google's statistical 3D models of the human head (`gnm::gnm_head::1.0`) and body (`gnm::gnm_body::1.0` and `gnm::gnm_body_deform::1.0`).

> **Scope:** Built for personal research and testing. It comes with no guarantees of stability or completeness. Contributions and issues are welcome.

## What is GNM?

[GNM](https://github.com/google/GNM) (Generative aNthropometric Model) is a family of parametric human models developed by Google. **GNM Head** models identity, expression, and head pose, including eyeballs, teeth, and tongue. **GNM Body**, a preview, extends it to the full body and hands. This project uses the NumPy backend only inside Houdini.

## Features

- Generates a 17,821-point / 17,662-quad head mesh with per-vertex UDIM UVs (`uv` vertex attribute, tiles 1001 to 1007).
- Runs on Houdini's bundled NumPy with no TensorFlow on the cook path; a single cook takes tens of milliseconds.
- Provides controls for random seeds, per-component offsets, semantic sampling (gender, ethnicity, expression), 68 OpenXR face shapes, and joint pose.
- Loads `.npz` GNM parameter files and `.json` OpenXR face-tracking recordings from disk.
- Fits the head to photos or videos through a companion Docker server (`server/`).
- Generates a 37,105-point full body with a KineFX skeleton, with controls for proportions, body shape, and expression, and poses it from an animated skeleton (see [GNM Body](#gnm-body)).

GNM itself is an external dependency: this repository holds no GNM code or model data and imports it from a separate clone via `PYTHONPATH`.

## Current limitations

- **Numbered sliders.** Most identity and expression components are statistical basis coefficients with no semantic labels; lower numbers make larger global changes.
- **No textures or materials.** The mesh carries UVs, but no material or skin texture is included.
- **One semantic label at a time.** Semantic sampling does not blend multiple labels.
- **The body is a preview.** Google ships no pose correction yet, so strong bends lose volume. The body has no face shapes, semantic identity, file input, or fitting of its own. Connect a GNM Head to use the head's.
- **External GNM clone required.** You need a local GNM checkout, two environment variables, and network access for the first model downloads.

## Requirements

- **Houdini 22** (tested with 22.0.429, bundled Python 3.13, NumPy 2.3). Houdini 21 does not work because GNM requires Python 3.12 or newer and Houdini 21 bundles 3.11.
- **GNM clone** from https://github.com/google/GNM (tested at commit `69a73d4`, 2026-12-21). The head needs commit `029b771` (2026-12-17) or later, and the body needs `fb0cc00` or later.

The commands below invoke `hython`, Houdini's bundled Python interpreter in Houdini's `bin/` directory. Add that directory to your `PATH`, or call `hython` by its full path.

## Installation

1. Clone this repository and [google/GNM](https://github.com/google/GNM).
2. Install the pure-Python dependencies into `deps/` from the repository root:

   ```sh
   hython -m pip install --target=./deps etils absl-py immutabledict jaxtyping typing_extensions
   ```

   Houdini provides NumPy, and the core generation path does not need TensorFlow.
3. Set two environment variables pointing at your local paths:
   - `GNM_HOUDINI` = root of this repository
   - `GNM_REPO` = root of your GNM clone
4. Make `houdini/packages/GNM.json` discoverable by Houdini. Set `HOUDINI_PACKAGE_DIR` to `$GNM_HOUDINI/houdini/packages`, or copy that file into your user preferences `packages/` folder (for example, `$HOME/houdini22.0/packages/`).
5. Download the model files (about 53 MB for the head model, 33 MB for the face shapes, and 79 MB for the body):

   ```sh
   hython -c "import gnm_hda; gnm_hda.get_model(); gnm_hda.face_shape_basis()"
   hython -c "import gnm_body; gnm_body.get_model()"
   ```

   If you skip this step, the first cook of each node downloads its model and the first use of a face shape downloads the face shapes. GNM caches `v4_0/gnm_head.npz`, `v4_0/gnm_openxr_head.npz`, and `v4_0/gnm_body.npz` in `GNM_CACHE_DIR`, or in `$XDG_CACHE_HOME/gnm/models` or `~/.cache/gnm/models`. For offline machines, copy those files to the same path.

## Usage

Launch Houdini and create a **GNM Head** (`gnm::gnm_head::1.0`) node in a SOP network. The node organizes its parameters into six tabs:

- **Identity.** Random seed/strength base face, multiparm offsets for head and teeth, eyeball sliders, and semantic gender/ethnicity sampling.
- **Expression.** Random seed/strength base expression, per-region multiparm offsets, iris slider, and semantic expression sampling.
- **Face Shapes.** 68 named `XR_ANDROID_face_tracking` shapes from `0` to `1`, applied before skinning so they follow the **Pose** tab.
- **Pose.** Axis-angle rotations in degrees for neck, head, and each eyeball, plus global translation.
- **Files.** External `.npz` GNM parameter files and `.json` OpenXR weight recordings (see [File formats](docs/file-formats.md)). A GNM file's expression can be scaled and its jitter smoothed.
- **Prediction.** Fit the head to a photo, video, or image sequence using the Docker server (see [Fitting a head to a plate](docs/fitting.md)).

### Semantic sampling quick start

1. On the **Identity** tab, set **Strength** to `0` so the random base face does not mask the sampled identity.
2. Set **Semantic Strength** to `1`.
3. Pick **Gender** and **Ethnicity**, then change **Semantic Seed** to try different faces with those labels.
4. For an expression, raise **Semantic Strength** on the **Expression** tab and pick an **Expression Label**.

The node samples on every cook, so all of these parameters can be animated.

### GNM Body

Create a **GNM Body** (`gnm::gnm_body::1.0`) node. It outputs a standing body in an A-pose with its feet on the floor, in meters, with a point group for each body region. The second output is the matching 64-joint rest skeleton, ready for KineFX nodes such as Rig Pose.

- **Identity.** Random seed/strength body, and offsets for the skeleton, body, face, teeth, hands, and eyeballs. Skeleton component 0 is overall height and component 1 is mostly arm length. **Bone Lengths** changes single bones: `0.1` makes a bone 10% longer.
- **Expression.** The same controls as on GNM Head. The same values give the same expression.
- **Head Input.** Connect a GNM Head to the optional input, and the body's face follows its expression and Face Shapes, including a fitted or smoothed GNM File. Turn on **Head and Eye Rotation** to turn the neck, head, and eyes of the third output too. Turn on **Head Shape** to give the body the head's shape, with a **Neck Blend** ramp for the transition along the neck. The head's position does not carry over.

To pose the body, connect three inputs to a **GNM Body Deform** (`gnm::gnm_body_deform::1.0`) node:

1. **Rest Body:** the first output of GNM Body, or an edited copy with the same points.
2. **Rest Skeleton:** the second output of GNM Body.
3. **Animated Skeleton:** the third output of GNM Body, which follows a connected GNM Head, or either skeleton after Rig Pose or other KineFX nodes.

The result matches GNM's own posing. Prefer it to Joint Deform, because it also computes the 24 helper joints that keep twisted limbs from collapsing. The animated skeleton needs GNM Body's joint names and axes, so motion from another skeleton must be retargeted first.

Identity values do not carry over between the head and body nodes, because the models describe identity differently. Use **Head Shape** instead.

### UV layout

Both nodes use the same UDIM tiles, and tiles 1002 to 1007 are identical on both. On the body, tile 1001 holds the skin of the whole body. The head's skin fills its top-left quarter with the head node's layout at half size, so a head texture fits there when scaled by 0.5:

| Tile | Part |
| :--- | :--- |
| 1001 | Skin |
| 1002 | Left eye interior: sclera, iris, and pupil |
| 1003 | Left eye exterior: cornea |
| 1004 | Right eye interior |
| 1005 | Right eye exterior |
| 1006 | Upper and lower teeth and gums |
| 1007 | Tongue |

Name textures by tile (such as `face.1001.png`) and load them as `face.<UDIM>.png`.

## Documentation

- [File formats](docs/file-formats.md) — `.npz` GNM parameter archives, OpenXR `.json` recordings, and `examples/` samples.
- [Fitting a head to a plate](docs/fitting.md) — **Prediction** tab workflow, estimated cameras, undo behavior, and video tracking.
- [Prediction server](server/README.md) — Docker/GPU setup, mock mode, HTTP API, and server tests.
- [Node help card](houdini/help/nodes/sop/gnm--gnm_head-1.0.txt) — parameter reference displayed when pressing `?` on the node in Houdini. The body nodes have their own: [GNM Body](houdini/help/nodes/sop/gnm--gnm_body-1.0.txt) and [GNM Body Deform](houdini/help/nodes/sop/gnm--gnm_body_deform-1.0.txt).

## Development

Run these commands from the repository root with the environment from [Installation](#installation):

```sh
# Rebuild the HDAs (reads group sizes from the models)
hython scripts/build_hda.py houdini/otls/gnm.gnm_head.1.0.hda
hython scripts/build_body_hda.py houdini/otls

# Verify the built HDAs end-to-end
hython scripts/verify_hda.py
hython scripts/verify_body_hda.py

# Run unit tests
hython -m unittest discover -s tests -v
```

Server and fit-client test commands are in [server/README.md](server/README.md#tests).

## License

This project (HDA, Python modules, and scripts) is released under the [MIT License](LICENSE).

GNM is licensed under the Apache License 2.0; see the [GNM repository](https://github.com/google/GNM). This repository does not redistribute any GNM code, model data, or weights.

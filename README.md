# GNM Houdini HDA

A Houdini digital asset (HDA) that generates human head meshes inside Houdini
using the GNM Head parametric model.

MVP: generate a random head mesh from two parameters, Seed and Strength.

## Requirements

- Houdini 21.0.729 (bundled Python 3.11.7 / numpy 1.26.4)
- A clone of GNM: https://github.com/google/GNM

## Installation

1. Clone this repository and make sure you have a GNM clone (e.g. `D:/dev/GNM`).

2. Use Houdini's hython to install the pure-Python dependencies into a local
   `deps/` directory:

   ```
   "D:/Programs/Side Effects Software/Houdini 21.0.729/bin/hython.exe" -m pip install --target=./deps etils absl-py immutabledict typing_extensions
   ```

   (numpy is provided by Houdini, so it is not installed. The core generation
   path does not require TensorFlow.)

3. Set two environment variables (pointing at your actual paths):

   - `GNM_HOUDINI` = the root of this repository (e.g. `D:/dev/gnm-houdini`)
   - `GNM_REPO` = your GNM clone (e.g. `D:/dev/GNM`)

4. Let Houdini load this repository's package by making
   `houdini/packages/GNM.json` discoverable. The simplest way is to set
   `HOUDINI_PACKAGE_DIR` to `$GNM_HOUDINI/houdini/packages`, or copy that JSON
   into your `$HOME/houdini21.0/packages/`.

## Usage

Launch Houdini and create a `GNM Head` node in a SOP context:

- `Seed`: change the number to get a different face.
- `Strength`: how far the face deviates from the average; 0 = the average face.

## Development

Rebuild the HDA:

```
"D:/Programs/Side Effects Software/Houdini 21.0.729/bin/hython.exe" scripts/build_hda.py houdini/otls/gnm.gnm_head.1.0.hda
```

Run the tests:

```
"D:/Programs/Side Effects Software/Houdini 21.0.729/bin/hython.exe" -m unittest discover -s tests -v
```

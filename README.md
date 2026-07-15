# GNM Houdini HDA

A Houdini digital asset (HDA) that generates human head meshes inside Houdini
using the GNM Head parametric model.

MVP: generate a random head mesh from two parameters, Seed and Strength.

## Requirements

- Houdini (tested with 21.0.729; bundled Python 3.11, numpy 1.26)
- A clone of GNM: https://github.com/google/GNM

The commands below call `hython`, Houdini's bundled Python interpreter. It lives
in Houdini's `bin/` directory — either add that directory to your `PATH` or
replace `hython` with its full path.

## Installation

1. Clone this repository and make sure you have a GNM clone.

2. Use Houdini's hython to install the pure-Python dependencies into a local
   `deps/` directory (run from the repository root):

   ```
   hython -m pip install --target=./deps etils absl-py immutabledict typing_extensions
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

## Usage

Launch Houdini and create a `GNM Head` node in a SOP context:

- `Seed`: change the number to get a different face.
- `Strength`: how far the face deviates from the average; 0 = the average face.

## Development

Rebuild the HDA (run from the repository root):

```
hython scripts/build_hda.py houdini/otls/gnm.gnm_head.1.0.hda
```

Run the tests:

```
hython -m unittest discover -s tests -v
```

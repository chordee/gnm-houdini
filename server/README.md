# GNM Prediction server

`server/` runs [GNM Prediction](https://github.com/google/GNM/tree/main/gnm/prediction) in Docker to fit GNM Head to photos and videos. It runs outside Houdini because Prediction requires TensorFlow Lite, JAX, and CUDA. The HDA's **Prediction** tab talks to it over HTTP (see [Fitting a head to a plate](../docs/fitting.md)), so the server can run on another machine.

## Requirements

- Docker with NVIDIA GPU support (for real fitting)
- About 15 GB for the container image
- About 3.4 GB in the `gnm-cache` volume for models downloaded on first start
- About 10 GB of RAM while the container runs

## Run

From `server/`:

```sh
docker compose up -d --build       # first start takes a few minutes
curl http://localhost:8002/health  # responds once models finish loading
```

Override the published port with `GNM_PORT` (default `8002`) and LiteRT CPU threads with `GNM_LITERT_THREADS` (default `4`).

### Mock mode

Start the server without models, a GPU, or NVIDIA's container runtime:

```sh
docker compose -f docker-compose.yaml -f docker-compose.mock.yaml up -d --build
```

Mock mode returns neutral parameters, one row per frame.

## HTTP API

| Endpoint | Behavior |
| :--- | :--- |
| `GET /health` | Returns `{"status": "ok", "mock_mode": ..., "models_loaded": ...}`. |
| `POST /fit` | Multipart upload. `plate` is one photo, one video, or an ordered image sequence. `request` is JSON (schema below). Returns HTTP `202` with job status. |
| `GET /jobs/{id}` | Returns job status (`queued`, `running`, `done`, `failed`, or `cancelled`), `frames`, `image_size`, `focal_length` (`[fx, fy]` in pixels), `elapsed`, `cached`, and `error` when failed. |
| `POST /jobs/{id}/cancel` | Marks a queued or running job as `cancelled`. A running fit finishes and writes to the cache for identical future requests, but the cancelled job does not report it. |
| `GET /jobs/{id}/download` | Downloads the result as a `.npz` file in the [GNM parameter format](../docs/file-formats.md), one row per frame. |

### `request` JSON schema

The HDA builds this payload in `fit_request` (`houdini/python/gnm_fit_client.py`). For each frame, `intrinsics` and the camera's OpenCV world-to-camera matrix come from `opencv_camera` in `houdini/python/gnm_camera.py`. The `world_to_camera` it sends is that matrix times the head's parent object-to-world matrix (`world_to_camera @ object_to_world`), so it maps the head's object space into the camera:

```json
{
	"frames": 48,
	"image_size": [1920, 1080],
	"intrinsics": [[[fx, 0, cx], [0, fy, cy], [0, 0, 1]], "..."],
	"world_to_camera": [[[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]], "..."]
}
```

- `frames` (optional): use only the first `frames` frames from a longer video or image sequence. The server keeps only those frames in memory, though it still reads the whole video once to count its frames.
- `accurate_tracking` (optional boolean): track video with the large landmark model, matching the **Accurate Tracking** toggle on the HDA.
- `force` (optional boolean): ignore cached results and fit again.
- `image_size` is the camera's `[width, height]` in pixels, which `intrinsics` refer to. The plate may be a scaled copy with the same aspect ratio, and the server then scales `intrinsics` to it.
- `world_to_camera` may change per frame, but `intrinsics` must stay constant across all frames.
- Send undistorted plates; the camera model has no lens distortion.
- Send `{}` (no camera fields) to place the camera at the origin and estimate the focal length.

The server returns cached results for identical requests unless `"force": true` is set.

## Performance

A photo finishes in under a minute. A video takes one to two minutes to start, then around ten seconds per frame, mostly CPU landmark detection. Actual speed depends on the host machine.

## Tests

From an environment with GNM Prediction, FastAPI, `python-multipart`, and `httpx` installed:

```sh
MOCK_MODE=1 python -m unittest discover -s server/tests -p test_server.py  # seconds
python -m unittest discover -s server/tests -p test_fit.py                 # needs a GPU; ~10 minutes
```

Run the HDA client tests under `hython`. Three tests require a running server and skip otherwise. Start the server in mock mode first, so these tests do not run real fits on the GPU:

```sh
GNM_SERVER_URL=http://localhost:8002 hython -m unittest tests.test_gnm_fit_client
```

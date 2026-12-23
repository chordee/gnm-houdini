"""GNM Prediction server for the gnm_head HDA.

POST /fit takes a plate (one photo, one video, or an image sequence in
order) and, optionally, the Houdini camera for each frame, and fits a head as
a job. The result is the GNM parameter file the HDA's Files tab reads.
"""

import asyncio
import hashlib
import io
import itertools
import json
import logging
import os
import pathlib
import time
import uuid
from contextlib import asynccontextmanager
from typing import Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

log = logging.getLogger("gnm_server")
logging.basicConfig(level=logging.INFO)

OUTPUT_DIR = pathlib.Path(os.environ.get("OUTPUT_DIR", "/workspace/output"))
MOCK_MODE = os.environ.get("MOCK_MODE", "1") == "1"
LITERT_THREADS = int(os.environ.get("GNM_LITERT_THREADS", "4"))
VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
# Part of every cache key, so results from older fitting code are not reused.
FIT_VERSION = "3"

_jobs: dict[str, dict] = {}
_models = None
_fit_lock = asyncio.Lock()
_tasks = {}  # by job id; the event loop keeps only weak references to tasks


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _models
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not MOCK_MODE:
        import gnm_fit
        log.info("loading GNM Prediction models ...")
        _models = await asyncio.to_thread(gnm_fit.load_models, LITERT_THREADS)
        log.info("models ready")
    yield


app = FastAPI(title="GNM Prediction server", lifespan=lifespan)


class FitRequest(BaseModel):
    frames: Optional[int] = None  # use only the plate's first frames
    image_size: Optional[list[int]] = None
    intrinsics: Optional[list[list[list[float]]]] = None  # one matrix per frame
    world_to_camera: Optional[list[list[list[float]]]] = None
    accurate_tracking: bool = False  # video only: GNM's slower ViT-L tracking
    force: bool = False


class JobStatus(BaseModel):
    job_id: str
    status: str  # queued | running | done | failed | cancelled
    frames: Optional[int] = None
    image_size: Optional[list[int]] = None  # the plate's width and height
    focal_length: Optional[list[float]] = None  # fx and fy, in pixels
    error: Optional[str] = None
    elapsed: Optional[float] = None
    cached: Optional[bool] = None


def _read(name, data, limit):
    import mediapy
    suffix = pathlib.PurePath(name).suffix.lower()
    if suffix in VIDEO_SUFFIXES:
        path = OUTPUT_DIR / f"upload-{uuid.uuid4().hex}{suffix}"
        path.write_bytes(data)
        try:
            with mediapy.VideoReader(str(path)) as reader:
                return np.array(list(itertools.islice(reader, limit)))
        finally:
            path.unlink()
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))[None]


def _decode(name, data, limit):
    try:
        frames = _read(name, data, limit)
    except Exception as exc:  # PIL, ffmpeg, and mediapy each raise their own errors
        raise ValueError(f"{name}: not a readable image or video ({exc}).") from exc
    if frames.ndim != 4 or len(frames) == 0:
        raise ValueError(f"{name}: no frames could be read.")
    return frames


def _plate_frames(files, limit=None):
    """Decodes the plate's first `limit` frames, or all of them, into
    (F, H, W, 3) uint8 frames."""
    if any(pathlib.PurePath(f[0]).suffix.lower() in VIDEO_SUFFIXES for f in files) and len(files) > 1:
        raise ValueError("Send one video, or one or more images, not both.")
    frames = [_decode(name, data, limit) for name, data in files[:limit]]
    sizes = {frame.shape[1:3] for frame in frames}
    if len(sizes) > 1:
        raise ValueError(f"The plate's images differ in size: {sorted(sizes)}.")
    frames = frames[0] if len(frames) == 1 else np.concatenate(frames)
    return frames[..., :3].astype(np.uint8, copy=False)


def _cameras(request, frames):
    """Validates the request's cameras and returns them in pixels of the plate,
    which may be a scaled copy of what the camera shot, such as a proxy."""
    if request.intrinsics is None and request.world_to_camera is None:
        return None, None
    if request.intrinsics is None or request.world_to_camera is None:
        raise ValueError("Send both intrinsics and world_to_camera, or neither.")
    count, height, width = frames.shape[:3]
    intrinsics = np.asarray(request.intrinsics, dtype=np.float64)
    world_to_camera = np.asarray(request.world_to_camera, dtype=np.float64)
    if intrinsics.shape != (count, 3, 3) or world_to_camera.shape != (count, 4, 4):
        raise ValueError(
            f"The plate has {count} frames, so send intrinsics ({count}, 3, 3) and"
            f" world_to_camera ({count}, 4, 4); got {intrinsics.shape} and"
            f" {world_to_camera.shape}.")
    if (request.image_size is None or len(request.image_size) != 2
            or min(request.image_size) < 1):
        raise ValueError("Send image_size, the camera's [width, height] in pixels.")
    camera_width, camera_height = request.image_size
    # One pixel of slack in the smaller of the two, whose size may be rounded: the
    # plate when it is a proxy, or the camera when it was set to a proxy's size.
    if (abs(width * camera_height - height * camera_width)
            > max(width, height, camera_width, camera_height)):
        raise ValueError(
            f"The plate {[width, height]} and the camera {request.image_size} have"
            " different aspect ratios. The plate may be a scaled copy of the camera's"
            " image, but not cropped or stretched.")
    if not (np.isfinite(intrinsics).all() and np.isfinite(world_to_camera).all()):
        raise ValueError("The cameras hold NaN or infinite values.")
    if not np.allclose(intrinsics, intrinsics[0], rtol=1e-6, atol=1e-6):
        raise ValueError("The intrinsics change between frames; the focal length must be fixed.")
    to_plate = np.diag([width / camera_width, height / camera_height, 1.0])
    return to_plate @ intrinsics, world_to_camera


def _cache_key(files, request):
    digest = hashlib.sha256()
    for name, data in files:
        digest.update(pathlib.PurePath(name).suffix.lower().encode())
        digest.update(hashlib.sha256(data).digest())
    settings = request.model_dump(exclude={"force"})
    digest.update(json.dumps(
        {"request": settings, "mock": MOCK_MODE, "fit": FIT_VERSION}, sort_keys=True).encode())
    return digest.hexdigest()


def _mock_fit(frames, intrinsics):
    count = len(frames)
    # A real fit keeps known focal lengths, or starts from max(width, height).
    if intrinsics is not None:
        focal = [float(intrinsics[0, 0, 0]), float(intrinsics[0, 1, 1])]
    else:
        focal = [float(max(frames.shape[1:3]))] * 2
    return {
        "identity": np.zeros((1, 253), np.float32),
        "expression": np.zeros((count, 383), np.float32),
        "rotations": np.zeros((count, 4, 3), np.float32),
        "translation": np.zeros((count, 3), np.float32),
    }, focal


def _run_fit(frames, intrinsics, world_to_camera, accurate_tracking, entry, job_id):
    """Fits, writes the result to a file of its own, then points the cache
    entry at it. Returns the result's path and focal lengths."""
    if MOCK_MODE:
        result, focal = _mock_fit(frames, intrinsics)
    else:
        import gnm_fit
        result, focal = gnm_fit.fit(
            _models, frames, intrinsics, world_to_camera, accurate_tracking)
    for name, values in {**result, "focal length": focal}.items():
        if not np.isfinite(values).all():
            raise ValueError(f"The fit failed: its {name} has values that are not finite.")
    # Results are never overwritten, so a job's download stays its own, and the
    # entry names its result with the metadata that belongs to it.
    npz_path = entry.with_name(f"{entry.stem}-{job_id}.npz")
    _replace(npz_path, lambda path: np.savez(path, version="4.0", **result))
    meta = {"npz": npz_path.name, "frames": len(frames), "focal_length": focal,
            "created": time.time()}
    _replace(entry, lambda path: path.write_text(json.dumps(meta, indent=2)))
    return npz_path, focal


def _replace(path, write):
    """Writes through a partial file renamed into place, so a reader sees the
    old file or the new one, never part of one."""
    partial = path.with_name(f"{path.stem}.partial{path.suffix}")
    try:
        write(partial)
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)


def _cached(entry):
    """The cache entry's metadata, if it names a result that exists."""
    if not entry.exists():
        return None
    meta = json.loads(entry.read_text())
    return meta if (OUTPUT_DIR / meta["npz"]).exists() else None


def _finish_from_cache(job, meta):
    _finish(job, status="done", npz_path=str(OUTPUT_DIR / meta["npz"]), cached=True,
            focal_length=meta["focal_length"])


def _finish(job, **values):
    job.update(elapsed=round(time.monotonic() - job["started_at"], 1), **values)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "mock_mode": MOCK_MODE, "models_loaded": _models is not None}


@app.post("/fit", status_code=202)
async def fit(plate: list[UploadFile] = File(...), request: str = Form("{}")) -> JobStatus:
    try:
        fit_request = FitRequest.model_validate_json(request)
        files = [(upload.filename or "", await upload.read()) for upload in plate]
        if fit_request.frames is not None and fit_request.frames < 1:
            raise ValueError(f"frames must be at least 1, not {fit_request.frames}.")
        # Keeps only the frames the fit uses, so a long video stays small in memory.
        frames = await asyncio.to_thread(_plate_frames, files, fit_request.frames)
        if fit_request.frames is not None and len(frames) < fit_request.frames:
            raise ValueError(
                f"The plate has {len(frames)} frames, so it cannot give {fit_request.frames}.")
        intrinsics, world_to_camera = _cameras(fit_request, frames)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    job_id = uuid.uuid4().hex
    _jobs[job_id] = {"status": "queued", "started_at": time.monotonic(), "frames": len(frames),
                     "image_size": [int(frames.shape[2]), int(frames.shape[1])]}
    entry = OUTPUT_DIR / f"{_cache_key(files, fit_request)}.json"
    task = asyncio.create_task(_run_job(
        job_id, frames, intrinsics, world_to_camera, fit_request.accurate_tracking, entry,
        fit_request.force))
    _tasks[job_id] = task
    task.add_done_callback(lambda _: _tasks.pop(job_id))
    log.info("[JOB] %s queued, %d frames", job_id[:8], len(frames))
    return job_status(job_id)


async def _run_job(job_id, frames, intrinsics, world_to_camera, accurate_tracking, entry,
                   force):
    job = _jobs[job_id]
    try:
        if not force and (meta := _cached(entry)):
            _finish_from_cache(job, meta)
            return
        async with _fit_lock:  # one fit at a time on the GPU
            # An identical request may have finished while this one waited.
            if not force and (meta := _cached(entry)):
                _finish_from_cache(job, meta)
                return
            job["status"] = "running"
            npz_path, focal = await asyncio.to_thread(
                _run_fit, frames, intrinsics, world_to_camera, accurate_tracking, entry, job_id)
        if job["status"] != "cancelled":
            _finish(job, status="done", npz_path=str(npz_path), cached=False, focal_length=focal)
    except Exception as exc:  # a job must not stay queued or running
        log.exception("[FAIL] %s", job_id[:8])
        if job["status"] != "cancelled":
            _finish(job, status="failed", error=str(exc)[-500:])


@app.get("/jobs/{job_id}")
def job_status(job_id: str) -> JobStatus:
    if job_id not in _jobs:
        raise HTTPException(404, f"Job {job_id} not found.")
    job = _jobs[job_id]
    elapsed = job.get("elapsed", round(time.monotonic() - job["started_at"], 1))
    return JobStatus(job_id=job_id, status=job["status"], frames=job.get("frames"),
                     image_size=job.get("image_size"), focal_length=job.get("focal_length"), error=job.get("error"),
                     elapsed=elapsed, cached=job.get("cached"))


# Async, so it runs on the event loop, between _run_job's checks and writes.
@app.post("/jobs/{job_id}/cancel")
async def cancel_job(job_id: str) -> JobStatus:
    if job_id not in _jobs:
        raise HTTPException(404, f"Job {job_id} not found.")
    job = _jobs[job_id]
    # A queued job's task ends now, which frees its frames. A running fit cannot
    # be interrupted. It finishes, and its result is cached for identical
    # requests, but this job does not report it.
    if job["status"] == "queued":
        _tasks[job_id].cancel()
    if job["status"] in ("queued", "running"):
        _finish(job, status="cancelled")
    return job_status(job_id)


@app.get("/jobs/{job_id}/download")
def download_job(job_id: str) -> FileResponse:
    if job_id not in _jobs:
        raise HTTPException(404, f"Job {job_id} not found.")
    job = _jobs[job_id]
    if job["status"] != "done":
        raise HTTPException(409, f"Job {job_id} has no result (status {job['status']}).")
    return FileResponse(job["npz_path"], media_type="application/octet-stream",
                        filename=f"gnm_fit_{job_id[:8]}.npz")

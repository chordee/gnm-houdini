"""Fits GNM Head to plate frames with GNM Prediction, through known cameras.

Cameras use OpenCV's convention, as `gnm_camera.opencv_camera` writes them in
Houdini: K in pixels and a world-to-camera matrix for column vectors. The fit
then comes out in the cameras' world, which is the Houdini scene.
"""

import dataclasses

import numpy as np
from gnm.prediction import gnm_loader
from gnm.prediction.fitter import camera as camera_module
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import first_order_fitter
from gnm.prediction.fitter import forward
from gnm.prediction.fitter import parameter_container
from gnm.prediction.fitter import parameters as parameters_module
from gnm.prediction.fitter.losses import face_losses
from gnm.prediction.fitter.processors import box as box_processor
from gnm.prediction.fitter.processors import gmr as gmr_processor
from gnm.prediction.fitter.processors import image_io
from gnm.prediction.fitter.processors import landmark_weights
from gnm.prediction.fitter.processors import landmarks as landmarks_processor
from gnm.prediction.fitter.processors import pipeline as pipeline_module
from gnm.prediction.fitter.processors import pnp_initializer
from gnm.prediction.fitter.scenarios import collection_builder
from gnm.prediction.fitter.scenarios import presets
from gnm.prediction.fitter.scenarios import scenario as scenario_module
from gnm.prediction.models import catalog
from gnm.prediction.predictors import gmr
from gnm.prediction.predictors import landmarks
from gnm.prediction.predictors.backends import tflite
from gnm.prediction.predictors.detectors import iterative_detector
from gnm.prediction.predictors.detectors import sliding_window_detector
from gnm.prediction.predictors.trackers import landmark_tracker
from gnm.shape import gnm_jax
from gnm.shape import gnm_numpy

Sharing = parameter_container.ParameterSharing

# A Houdini camera at the origin, looking down -z with y up, in OpenCV terms.
HOUDINI_DEFAULT_WORLD_TO_CAMERA = np.diag([1.0, -1.0, -1.0, 1.0])


@dataclasses.dataclass(frozen=True)
class Models:
    landmark: landmarks.LandmarkModel
    tracker: landmarks.LandmarkModel  # GLR edge_xxs, to find and follow the face in videos
    gmr: gmr.GMRModel
    gnm_np: gnm_numpy.GNM
    gnm_jnp: gnm_jax.GNM


def load_models(litert_threads=4):
    version, variant = gnm_numpy.GNMMajorVersion.V4, gnm_numpy.GNMVariant.HEAD
    options = tflite.TFLiteOptions(num_threads=litert_threads)
    gnm_np = gnm_loader.load_gnm_from_remote(gnm_numpy.GNM, version=version, variant=variant)
    return Models(
        landmark=landmarks.LandmarkModel.from_remote(
            version=version, variant=variant,
            preset=catalog.LandmarkModelPreset.VIT_LARGE, backend_options=options),
        tracker=landmarks.LandmarkModel.from_remote(
            version=version, variant=variant,
            preset=catalog.LandmarkModelPreset.EDGE_XXS, backend_options=options),
        gmr=gmr.GMRModel.from_remote(
            version=version, variant=variant, preset=catalog.GMRModelPreset.VIT_LARGE,
            signature="inference_with_camera_to_image", backend_options=options),
        gnm_np=gnm_np,
        gnm_jnp=gnm_jax.GNM.from_gnm(gnm_np),
    )


def camera_moves(world_to_camera):
    """Whether the camera differs between frames. The tolerance is absolute
    only, so a small move far from the origin still counts."""
    return not np.allclose(world_to_camera, world_to_camera[0], rtol=0, atol=1e-9)


def default_camera(width, height, frames):
    """A Houdini camera at the origin, with GNM's starting focal length."""
    focal = float(max(width, height))
    intrinsics = np.array([[focal, 0.0, width / 2], [0.0, focal, height / 2], [0.0, 0.0, 1.0]])
    return np.repeat(intrinsics[None], frames, 0), np.repeat(
        HOUDINI_DEFAULT_WORLD_TO_CAMERA[None], frames, 0)


def fit(models, frames, intrinsics=None, world_to_camera=None, accurate_tracking=False):
    """Fits one head to `frames` (F, H, W, 3) uint8, seen through the cameras.

    `intrinsics` (F, 3, 3) and `world_to_camera` (F, 4, 4) are per frame, and
    the intrinsics must be the same for every frame. Without them, the camera
    is a Houdini camera at the origin and its focal length is fitted too.
    `accurate_tracking` follows a video's face as GNM's example does, with
    ViT-L throughout: several times slower, for shots the faster tracking
    loses.

    Returns GNM parameters in the cameras' world, one row per frame, in the
    format the HDA's Files tab reads, and the fitted focal lengths (fx, fy) in
    pixels.
    """
    frames = np.asarray(frames, dtype=np.uint8)
    count, height, width = frames.shape[:3]
    known = intrinsics is not None
    if not known:
        intrinsics, world_to_camera = default_camera(width, height, count)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    world_to_camera = np.asarray(world_to_camera, dtype=np.float64)
    if intrinsics.shape != (count, 3, 3) or world_to_camera.shape != (count, 4, 4):
        raise ValueError(
            f"Expected {count} cameras with intrinsics (F, 3, 3) and world_to_camera"
            f" (F, 4, 4), got {intrinsics.shape} and {world_to_camera.shape}.")
    if not np.allclose(intrinsics, intrinsics[0], rtol=1e-6, atol=1e-6):
        raise ValueError("The intrinsics change between frames; the focal length must be fixed.")

    video = count > 1
    moving = video and camera_moves(world_to_camera)
    sharing = parameters_module.CameraSharing(
        intrinsics=Sharing.PER_VIEW,
        extrinsics=Sharing.PER_FRAME_VIEW if moving else Sharing.PER_VIEW)
    camera = camera_module.Camera.from_opencv(
        intrinsic_matrix=intrinsics[0].reshape(1, 1, 1, 3, 3),
        world_to_camera=(world_to_camera if moving else world_to_camera[:1]).reshape(
            1, -1, 1, 4, 4),
        image_size=np.array([width, height], dtype=np.float32).reshape(1, 1, 1, 2),
        optimize_focal_length=not known,
        sharing=sharing.extrinsics,
        intrinsics_sharing=sharing.intrinsics)

    scenario = (scenario_module.Scenario.SINGLE_PERSON_VIDEO if video
                else scenario_module.Scenario.SINGLE_PERSON_IMAGE)
    builder = collection_builder.CollectionBuilder.from_scenario(
        scenario, gnm_np=models.gnm_np,
        image_processor=image_io.ImageProcessor.from_images(list(frames)),
        camera=camera, camera_sharing=sharing)
    if video:
        # GNM's video example finds the first face with a sliding window and
        # tracks with ViT-L. Finding it iteratively and tracking with edge_xxs
        # was about 3x faster on GNM's sample clips, with no worse a fit: the
        # dense landmarks the fit uses still come from ViT-L. See issue #20.
        if accurate_tracking:
            tracker = landmark_tracker.LandmarkTracker(
                model=models.landmark,
                detector=sliding_window_detector.SlidingWindowDetector(model=models.landmark))
        else:
            tracker = landmark_tracker.LandmarkTracker(
                model=models.tracker,
                detector=iterative_detector.IterativeDetector(model=models.tracker))
        boxes = box_processor.DetectorTrackerBoxProcessor(tracker=tracker)
    else:
        boxes = box_processor.IndependentImageBoxProcessor(
            detector=iterative_detector.IterativeDetector(model=models.landmark))
    fitter = first_order_fitter.FirstOrderFitter(
        stages=presets.video_preset() if video else presets.single_image_preset(),
        forward_fn=lambda parameters, collection: forward.landmark_fitting_forward(
            gnm_jnp=models.gnm_jnp, parameters=parameters, collection=collection),
        losses=face_losses.build_face_loss(gnm_np=models.gnm_np),
        verbose=False)
    # GNM's examples also run IntrinsicsFromImageSizeProcessor, which would
    # replace the known focal length, so it is left out.
    pipeline = pipeline_module.ProcessorPipeline(processors=(
        builder.processors[0],
        boxes,
        landmarks_processor.DenseLandmarksProcessor(
            model=models.landmark, refinement_steps=1 if video else 0),
        *builder.processors[1:],
        landmark_weights.OutOfFrameWeightsProcessor(),
        gmr_processor.GMRProcessor(model=models.gmr, gnm_np=models.gnm_np),
        pnp_initializer.GNMPnPInitializer(gnm_np=models.gnm_np),
        fitter,
    ))
    _, fitted = pipeline.process(
        collection_module.Collection(), parameters_module.FittingParameters())

    def rows(parameter, shape):
        # (P, F, U, ...) with one person and one view, broadcast to all frames.
        value = np.asarray(parameter.value)[0, :, 0]
        return np.broadcast_to(value, (count, *shape)).astype(np.float32)

    gnm = fitted.gnm
    result = {
        "identity": rows(gnm.identity, (models.gnm_np.identity_dim,))[:1],
        "expression": rows(gnm.expression, (models.gnm_np.expression_dim,)),
        "rotations": rows(gnm.rotations, (models.gnm_np.num_joints, 3)),
        "translation": rows(gnm.translation, (3,)),
    }
    focal = [float(f) for f in np.asarray(fitted.camera.focal_length.value).reshape(-1)[:2]]
    return result, focal

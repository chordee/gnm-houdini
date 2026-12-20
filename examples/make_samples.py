"""Write the sample files for the Files tab. Run with hython.

Usage:
  hython examples/make_samples.py

Writes gnm_sample.npz and openxr_sample.json next to this script.
"""

import json
import os

import numpy as np

import gnm_hda
from gnm.shape import semantic_sampler


def ease(x):
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(x, 0.0, 1.0))


def gnm_sample(path, frames=72):
    """A face that goes from neutral to happy to surprise while the head turns."""
    model = gnm_hda.get_model()
    t = np.linspace(0.0, 1.0, frames)
    identity = gnm_hda.semantic_identity(
        semantic_sampler.Gender.FEMALE, semantic_sampler.Ethnicity.ASIAN, 3)
    happy = gnm_hda.semantic_expression(semantic_sampler.Expression.HAPPY, 1)
    surprise = gnm_hda.semantic_expression(semantic_sampler.Expression.SURPRISE, 1)
    expression = (ease(2 * t)[:, None] * happy
                  + ease(2 * t - 1)[:, None] * (surprise - happy))
    joints = list(model.joint_names)
    rotations = np.zeros((frames, model.num_joints, 3))
    rotations[:, joints.index("neck"), 0] = np.deg2rad(-8.0) * np.sin(np.pi * t)
    rotations[:, joints.index("head"), 1] = np.deg2rad(25.0) * np.sin(2 * np.pi * t)
    for eye in ("left_eye", "right_eye"):
        rotations[:, joints.index(eye), 1] = np.deg2rad(-15.0) * np.sin(2 * np.pi * t)
    np.savez(path, identity=identity, expression=expression, rotations=rotations,
             version="4.0")


def openxr_sample(path, fps=30, seconds=3.0):
    """Blinks at 0.8 s and 2.4 s, the jaw opens from 1 s to 2 s, a smile from 1.6 s."""
    frames = []
    for i in range(int(fps * seconds)):
        time = i / fps
        blink = max(0.0, 1.0 - min(abs(time - 0.8), abs(time - 2.4)) / 0.08)
        jaw = 0.7 * ease((time - 1.0) / 0.4) * ease((2.0 - time) / 0.4)
        smile = ease((time - 1.6) / 0.5)
        weights = {
            "eyes_closed_l": blink, "eyes_closed_r": blink, "jaw_drop": jaw,
            "lip_corner_puller_l": smile, "lip_corner_puller_r": smile,
            "cheek_raiser_l": 0.6 * smile, "cheek_raiser_r": 0.6 * smile,
        }
        frames.append({"weights": {name: round(float(value), 4)
                                   for name, value in weights.items() if value}})
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"fps": fps, "frames": frames}, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    gnm_sample(os.path.join(here, "gnm_sample.npz"))
    openxr_sample(os.path.join(here, "openxr_sample.json"))
    print("wrote samples to", here)

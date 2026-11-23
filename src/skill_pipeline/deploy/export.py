"""The part of a trained ACT policy that goes into ONNX / TensorRT, and real inputs to test it with.

    ACTDeployable(policy)          the network only: normalised images + state in, normalised actions out
    real_inputs(checkpoint, n)     n real frames from the checkpoint's own demos, normalised like at run time

What is inside the deployable network and what stays outside (see docs/act_quantisation.html):

    outside, before   simulator obs -> 8-d state, flipped images         (evaluation.sim.to_policy_input)
                      (x - mean) / std with the dataset statistics      (LeRobot preprocessor)
    INSIDE            ResNet18 x2 cameras -> tokens -> encoder x4 -> decoder x1 -> action head
    outside, after    action * std + mean                               (LeRobot postprocessor)
                      queue of 50 actions, execute n_action_steps        (our own loop)

The VAE encoder is not called: at run time ACT feeds a latent of zeros, so the export never contains it.
Which layers then run in INT8 / FP16 / FP32 is decided in skill_pipeline.deploy.precision.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

INPUT_NAMES = ["scene_image", "wrist_image", "state"]
OUTPUT_NAMES = ["actions"]


class ACTDeployable(nn.Module):
    """ACT's network with plain tensors in and out, the form ONNX export needs.

    forward(scene_image (1,3,256,256), wrist_image (1,3,256,256), state (1,8)) -> actions (1,chunk,7)

    All inputs and outputs are NORMALISED (as the LeRobot pre/post-processors produce and expect).
    This calls the exact same ACT forward pass LeRobot uses at inference (policy.predict_action_chunk),
    only with the dict-of-lists input replaced by three tensors.
    """

    def __init__(self, policy):
        super().__init__()
        self.act = policy.model.eval()          # the ACT nn.Module (VAE unused in eval mode)
        self.image_keys = list(policy.config.image_features)  # [scene, wrist] order the model was trained on
        assert len(self.image_keys) == 2, f"expected 2 cameras, got {self.image_keys}"

    def forward(self, scene_image: torch.Tensor, wrist_image: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        batch = {"observation.state": state, "observation.images": [scene_image, wrist_image]}
        actions, _ = self.act(batch)
        return actions


def real_inputs(checkpoint: Path, n: int, device: str = "cpu", seed: int = 0,
                demos: slice = slice(0, 4)) -> list[dict[str, torch.Tensor]]:
    """n real frames from the demos this checkpoint was trained on, after the checkpoint's preprocessor.

    demos picks which of the run's demos to sample from (default: the first 4, used for parity checks;
    calibration uses the others, so the two sets never share a demo). Frames are spread over the chosen
    demos so they cover reaching, grasping and placing.
    Returned as dicts with the ONNX input names, each tensor with a batch dimension of 1.
    """
    from skill_pipeline.checkpoints import load_policy
    from skill_pipeline.data.torch_dataset import make_dataset

    run_dir = Path(checkpoint).resolve().parents[2]          # .../<run>/checkpoints/<step>/pretrained_model
    episodes = json.loads((run_dir / "run.json").read_text())["episodes"][demos]
    policy, pre, _ = load_policy(checkpoint, device)
    ds = make_dataset(episodes, policy.config.chunk_size, fps=10)
    keys = list(policy.config.image_features)
    rng = np.random.default_rng(seed)
    frames = []
    for i in sorted(rng.choice(len(ds), size=min(n, len(ds)), replace=False).tolist()):
        s = ds[i]
        b = pre({k: v.unsqueeze(0) for k, v in s.items() if k.startswith("observation.")})
        frames.append({"scene_image": b[keys[0]].float(), "wrist_image": b[keys[1]].float(),
                       "state": b["observation.state"].float()})
    return frames

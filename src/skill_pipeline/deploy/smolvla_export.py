"""The parts of a trained SmolVLA policy that go into ONNX / TensorRT, and real inputs to test them with.

SmolVLA cannot be exported as one network like ACT, because one prediction is a loop:

    prefix network      2 camera images + instruction + state  ->  key/value cache of the 16 VLM layers
    (once)              (SigLIP vision encoder, 16 language layers)
    expert step         noisy action chunk x_t + time t + the cache  ->  velocity v_t
    (num_steps = 10x)   (action expert, 16 layers that read the cache)
    loop                x_1 = noise;  x_{t+dt} = x_t + dt * v_t  for t = 1, 0.9, ..., 0.1  ->  x_0 = actions

The two networks are exported separately; the 10-step loop stays in Python (sample_actions below). This
also lets each network get its own precision later (e.g. INT8 vision + language, FP16 expert).

What is inside the engines and what stays outside (in LeRobot's own code):

    outside, before   normalise state, tokenise instruction           (LeRobot preprocessor)
                      resize images to 512x512 + scale to [-1, 1],    (policy.prepare_images / prepare_state)
                      pad state from 8 to 32 numbers
    INSIDE            prefix network, expert step
    outside           the 10-step loop, the starting noise            (sample_actions below)
    outside, after    cut actions from 32 to 7 numbers, un-normalise  (policy + LeRobot postprocessor)
                      queue of actions, execute n_action_steps        (policy.select_action)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks

N_VLM_LAYERS = 16

PREFIX_INPUTS = ["image_0", "image_1", "lang_tokens", "lang_mask", "state"]
CACHE_NAMES = [f"{kind}_{i}" for i in range(N_VLM_LAYERS) for kind in ("key", "value")]
PREFIX_OUTPUTS = ["prefix_pad_mask", *CACHE_NAMES]
EXPERT_INPUTS = ["x_t", "timestep", "prefix_pad_mask", *CACHE_NAMES]
EXPERT_OUTPUTS = ["v_t"]


# ============================================================================ vision position ids
def trained_position_ids(n_per_side: int, dtype: torch.dtype) -> torch.Tensor:
    """The position number of each image patch, computed the way the vision encoder computes it in `dtype`.

    Hugging Face's SmolVLM embeddings (SmolVLMVisionEmbeddings.forward) compute each patch's row as a
    fraction  row / 32 * (1 - 1e-6)  IN THE IMAGE'S NUMBER FORMAT and look up which of 32 buckets it
    falls in. The result depends on the format:
        bfloat16 / float16   (1 - 1e-6) rounds to 1.0  ->  rows 0, 1, 2, ..., 31     (intended)
        float32              rows 0, 0, 1, ..., 30: every patch shifted by one row and one column
    Our SmolVLA was trained and evaluated in bfloat16, so its action expert learned from features with
    rows 0..31. Returns (n_per_side**2,) int64 ids = row * n_per_side + column.
    """
    boundaries = torch.arange(1 / n_per_side, 1.0, 1 / n_per_side)
    fractions = torch.arange(n_per_side, dtype=dtype) / n_per_side * (1 - 1e-6)
    rows = torch.bucketize(fractions, boundaries, right=True)
    return (rows[:, None] * n_per_side + rows[None, :]).flatten()


def pin_vision_position_ids(model, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Make the vision encoder use fixed patch positions, the ones it had in `dtype` (training).

    Replaces SmolVLMVisionEmbeddings.forward on this model instance with: patch embedding + position
    embedding of a constant id list. Two reasons:
      1. the exported network gets the trained positions whatever number format it later runs in
         (an FP32 export would otherwise bake in the shifted rows, see trained_position_ids)
      2. a PyTorch FP32 reference then differs from the bf16 model by rounding only, not by positions
    Valid because every image is resized to the full 512x512 (no patch is masked out), which is the case
    for SmolVLA's prepare_images. Returns the ids used.
    """
    embeddings = model.vlm_with_expert.vlm.model.vision_model.embeddings
    ids = trained_position_ids(embeddings.num_patches_per_side, dtype)
    embeddings.register_buffer("pinned_position_ids", ids.to(embeddings.position_embedding.weight.device),
                               persistent=False)

    def forward(pixel_values, patch_attention_mask=None):
        patches = embeddings.patch_embedding(pixel_values).flatten(2).transpose(1, 2)   # (B, 1024, 768)
        return patches + embeddings.position_embedding(embeddings.pinned_position_ids)[None]

    embeddings.forward = forward
    return ids


class SmolVLAPrefix(nn.Module):
    """The VLM pass: everything the action expert later reads, computed once per prediction.

    forward(image_0, image_1 (1,3,512,512) in [-1,1], lang_tokens (1,48) int64, lang_mask (1,48) bool,
            state (1,32))
        -> prefix_pad_mask (1,L) bool, then key_0, value_0, ..., key_15, value_15, each (1,L,5,64)

    L = prefix length (2 x 64 image tokens + 48 instruction tokens + 1 state token). The calls are the same
    ones VLAFlowMatching.sample_actions makes before its denoising loop.
    """

    def __init__(self, model):
        super().__init__()
        self.model = model          # VLAFlowMatching (policy.model)

    def forward(self, image_0, image_1, lang_tokens, lang_mask, state):
        batch = image_0.shape[0]
        img_masks = [torch.ones(batch, dtype=torch.bool, device=image_0.device)] * 2   # both cameras present
        embs, pad_mask, att_mask = self.model.embed_prefix([image_0, image_1], img_masks, lang_tokens,
                                                           lang_mask, state=state)
        att_2d = make_att_2d_masks(pad_mask, att_mask)
        position_ids = torch.cumsum(pad_mask, dim=1) - 1
        _, cache = self.model.vlm_with_expert.forward(
            attention_mask=att_2d, position_ids=position_ids, past_key_values=None,
            inputs_embeds=[embs, None], use_cache=True, fill_kv_cache=True)
        outputs = [pad_mask]
        for i in range(N_VLM_LAYERS):
            outputs += [cache[i]["key_states"], cache[i]["value_states"]]
        return tuple(outputs)


class SmolVLAExpertStep(nn.Module):
    """One flow-matching step of the action expert: how to move the noisy chunk towards the actions.

    forward(x_t (1,50,32), timestep (1,), prefix_pad_mask (1,L), key_0, value_0, ..., key_15, value_15)
        -> v_t (1,50,32)

    The same call VLAFlowMatching.sample_actions makes in each iteration of its loop (denoise_step).
    """

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x_t, timestep, prefix_pad_mask, *cache_tensors):
        cache = {}
        for i in range(N_VLM_LAYERS):
            cache[i] = {"key_states": cache_tensors[2 * i], "value_states": cache_tensors[2 * i + 1]}
        return self.model.denoise_step(prefix_pad_mask, cache, x_t, timestep)


def sample_actions(prefix, expert_step, inputs: dict, noise: torch.Tensor, num_steps: int) -> torch.Tensor:
    """One prediction with the split networks: the loop of VLAFlowMatching.sample_actions, unchanged.

    Args:
        prefix        callable(**inputs) -> {name: tensor} with PREFIX_OUTPUTS (PyTorch, onnxruntime or TensorRT)
        expert_step   callable(**{x_t, timestep, prefix_pad_mask, key_i, value_i}) -> {"v_t": tensor}
        inputs        the PREFIX_INPUTS tensors (from network_inputs)
        noise         starting point x_1, (1, chunk, 32)
        num_steps     flow-matching steps (10)

    Returns the action chunk x_0, (1, chunk, 32), still normalised and padded to 32 numbers.
    """
    cache = prefix(**inputs)
    dt = -1.0 / num_steps
    x_t = noise
    for step in range(num_steps):
        timestep = torch.full((noise.shape[0],), 1.0 + step * dt, dtype=torch.float32, device=noise.device)
        v_t = expert_step(x_t=x_t, timestep=timestep, **cache)["v_t"]
        x_t = x_t + dt * v_t.float()
    return x_t


def as_named(module: nn.Module, input_names: list[str], output_names: list[str]):
    """Make a PyTorch wrapper callable like an engine: keyword inputs in, {output name: tensor} out."""
    def call(**feeds):
        out = module(*[feeds[name] for name in input_names])
        out = out if isinstance(out, tuple) else (out,)
        return dict(zip(output_names, out))
    return call


def network_inputs(policy, batch: dict) -> dict[str, torch.Tensor]:
    """A pre-processed batch -> the prefix network's inputs, prepared exactly as the policy does it."""
    images, _ = policy.prepare_images(batch)
    return {
        "image_0": images[0], "image_1": images[1],
        "lang_tokens": batch["observation.language.tokens"],
        "lang_mask": batch["observation.language.attention_mask"].bool(),
        "state": policy.prepare_state(batch),
    }


def real_inputs(checkpoint: Path, n: int, device: str = "cpu", seed: int = 0,
                demo_positions: slice = slice(None)) -> list[dict[str, torch.Tensor]]:
    """n real frames (as prefix-network inputs) from the demos this checkpoint was trained on.

    The generalist was trained on all 8 tasks, so frames are taken from demos spread over the whole list.
    demo_positions picks which of those demos may be used (e.g. every 2nd for one purpose, the others for
    another, so two sets never share a demo).
    """
    from skill_pipeline.checkpoints import load_policy
    from skill_pipeline.data.torch_dataset import make_dataset

    run_dir = Path(checkpoint).resolve().parents[2]          # .../<run>/checkpoints/<step>/pretrained_model
    demos = json.loads((run_dir / "run.json").read_text())["episodes"][demo_positions]
    demos = [demos[i] for i in np.linspace(0, len(demos) - 1, min(16, len(demos))).astype(int)]
    policy, preprocessor, _ = load_policy(checkpoint, device)
    dataset = make_dataset(demos, policy.config.chunk_size, fps=10)
    rng = np.random.default_rng(seed)

    frames = []
    for i in sorted(rng.choice(len(dataset), size=min(n, len(dataset)), replace=False).tolist()):
        sample = dataset[i]
        raw = {k: v.unsqueeze(0) for k, v in sample.items() if k.startswith("observation.")}
        raw["task"] = [sample["task"]]
        with torch.inference_mode():
            frames.append({k: v.float() if v.is_floating_point() else v
                           for k, v in network_inputs(policy, preprocessor(raw)).items()})
    return frames

"""Build everything a SmolVLA fine-tuning run needs. The loop itself is shared: skill_pipeline.train.loop.

SmolVLA is trained as a GENERALIST: one model on the demos of all experiment tasks at once (the
per-task specialists are ACT). Every batch mixes tasks; the instruction text is the only thing that
tells the model which task a sample belongs to, e.g. "put the bowl on the stove" vs "... on the plate"
from the same starting scene. The training-data instructions match the simulator's word for word.

What differs from ACT:

    starting point   pretrained weights (lerobot/smolvla_base), not random ones
    inputs           the instruction text is used: the preprocessor tokenises it for the VLM
    loss             flow matching: the model learns to turn noise into the demo's action chunk.
                     No L1 / KL; one MSE number per batch
    trainable part   VLM frozen, action expert + small projection layers train (100M of 450M weights)
    learning rate    warm-up + cosine decay (ACT used a constant rate)

The pieces are the ones lerobot-train uses for `--policy.path=lerobot/smolvla_base`: the pretrained
config and weights, make_pre_post_processors with this dataset's statistics, SmolVLA's AdamW preset and
cosine scheduler. One deliberate difference: lerobot-train keeps the pretrained camera names
(camera1-3) and needs a rename map; here the policy's features are set from the LIBERO dataset itself,
so the model reads observation.images.image / image2 directly and no rename map is needed.
"""

from __future__ import annotations

import torch
from lerobot.datasets.utils import dataset_to_policy_features
from lerobot.configs.types import FeatureType
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

from skill_pipeline.data.libero import LiberoData
from skill_pipeline.data.torch_dataset import episodes_for, make_dataset
from skill_pipeline.tasks import get_task
from skill_pipeline.train.config import RunConfig, smolvla_config


def build(cfg: RunConfig) -> dict:
    """Data, pretrained model, processors, optimizer and learning-rate schedule."""
    torch.manual_seed(cfg.experiment.seed)
    policy_cfg = smolvla_config(cfg)

    data = LiberoData()
    tasks = [get_task(k) for k in cfg.experiment.tasks]
    episodes = episodes_for(data, tasks, cfg.experiment.n_demos, cfg.experiment.seed)
    dataset = make_dataset(episodes, chunk_size=policy_cfg.chunk_size, fps=data.fps)

    # Our features, under our names: 2 cameras (3x256x256), 8-d state, 7-d action.
    features = dataset_to_policy_features(dataset.meta.features)
    policy_cfg.output_features = {k: f for k, f in features.items() if f.type is FeatureType.ACTION}
    policy_cfg.input_features = {k: f for k, f in features.items() if f.type is not FeatureType.ACTION}

    # strict=True: every pretrained tensor must find its place (LeRobot's default only logs mismatches).
    policy = SmolVLAPolicy.from_pretrained(policy_cfg.pretrained_path, config=policy_cfg, strict=True)

    # Fresh processors (tokeniser, normaliser) with THIS dataset's statistics; the pretrained ones hold
    # the statistics of smolvla_base's training robots, which mean nothing for the Franka arm.
    preprocessor, postprocessor = make_pre_post_processors(policy_cfg, dataset_stats=dataset.meta.stats)

    # Only weights that train go to the optimizer (the frozen VLM has requires_grad=False).
    trainable = [p for p in policy.parameters() if p.requires_grad]
    optimizer = policy_cfg.get_optimizer_preset().build(trainable)
    scheduler = policy_cfg.get_scheduler_preset().build(optimizer, num_training_steps=cfg.train.steps)

    t = cfg.train
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=t.batch_size, shuffle=True, num_workers=t.num_workers,
        pin_memory=t.device == "cuda", drop_last=True, persistent_workers=t.num_workers > 0)
    return dict(data=data, episodes=episodes, dataset=dataset, policy=policy, preprocessor=preprocessor,
                postprocessor=postprocessor, optimizer=optimizer, scheduler=scheduler, loader=loader)

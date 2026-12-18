"""Build everything an ACT training run needs. The loop itself is shared: skill_pipeline.train.loop.

ACT is trained from scratch: every architecture setting comes from the JSON config file, read and
checked by skill_pipeline.train.config. Its loss is L1 + kl_weight * KL, at a constant learning rate.

Every piece is the one lerobot-train uses (make_policy, make_pre_post_processors, ACT's optimizer
parameter groups), so a model from this loop behaves like one from lerobot-train.
"""

from __future__ import annotations

import torch
from lerobot.policies.factory import make_policy, make_pre_post_processors

from skill_pipeline.data.libero import LiberoData
from skill_pipeline.data.torch_dataset import episodes_for, make_dataset
from skill_pipeline.tasks import get_task
from skill_pipeline.train.config import RunConfig, act_config


def build(cfg: RunConfig):
    """Everything the loop needs: data, model, processors, optimizer."""
    torch.manual_seed(cfg.experiment.seed)
    policy_cfg = act_config(cfg)

    data = LiberoData()
    tasks = [get_task(k) for k in cfg.experiment.tasks]
    episodes = episodes_for(data, tasks, cfg.experiment.n_demos, cfg.experiment.seed)
    # The dataset's action chunk must match the model's chunk_size: one setting, read from the file.
    dataset = make_dataset(episodes, chunk_size=policy_cfg.chunk_size, fps=data.fps)

    # make_policy reads the dataset's features (2 cameras, 8-d state, 7-d action) and sizes the
    # network's input and output layers to match. This is why one ACT class fits ALOHA and LIBERO.
    policy = make_policy(policy_cfg, ds_meta=dataset.meta)

    # The preprocessor normalises with the dataset's mean and std. Note: these statistics are computed
    # over the WHOLE lerobot/libero dataset (all 40 tasks), exactly as lerobot-train does.
    preprocessor, postprocessor = make_pre_post_processors(policy_cfg, dataset_stats=dataset.meta.stats)

    # AdamW over ACT's two parameter groups: the ResNet backbone (optimizer_lr_backbone) and the rest.
    optimizer = torch.optim.AdamW(policy.get_optim_params(), lr=policy_cfg.optimizer_lr,
                                  weight_decay=policy_cfg.optimizer_weight_decay)

    t = cfg.train
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=t.batch_size, shuffle=True, num_workers=t.num_workers,
        pin_memory=t.device == "cuda", drop_last=True, persistent_workers=t.num_workers > 0)
    return dict(data=data, episodes=episodes, dataset=dataset, policy=policy, preprocessor=preprocessor,
                postprocessor=postprocessor, optimizer=optimizer, scheduler=None, loader=loader)

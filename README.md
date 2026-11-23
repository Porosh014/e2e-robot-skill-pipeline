# aloha-act-eval

An end-to-end robot learning loop (**data → train → eval → analysis**) for the
[ACT](https://arxiv.org/abs/2304.13705) (Action Chunking with Transformers) policy on the
bimanual ALOHA **transfer-cube** task in MuJoCo simulation, built on
[LeRobot](https://github.com/huggingface/lerobot) 0.4.4.

## Setup

```bash
conda env create -f environment.yml     # python 3.10, ffmpeg, this repo (editable) + lerobot[aloha]
conda activate aloha-act                # also sets MUJOCO_GL=egl for headless rendering
```

`requirements.lock.txt` pins every package version of the working environment
(torch 2.10.0+cu128, which supports Blackwell GPUs (sm_120)).

## Layout

```
configs/                    training configs (one JSON per experiment)
scripts/inspect_dataset.py  step 1: data inspection -> outputs/data_inspection/
scripts/train.py            step 2: lerobot-train with TensorBoard logging
src/aloha_act_eval/         reusable code (TensorBoard logger; eval analysis to come)
notebooks/                  exploration
outputs/                    datasets reports, checkpoints, eval videos (gitignored)
```

## 1. Data

```bash
python scripts/inspect_dataset.py --repo-id lerobot/aloha_sim_transfer_cube_human
```

Dataset: 50 human demos × 400 frames at 50 fps (8 s), one 480×640 top camera, 14-D state and
14-D action (2 arms × [6 joints + gripper], absolute joint positions in rad).

What the inspection found:

| Check | Result | Why it matters for ACT |
|---|---|---|
| Near-constant dims | none | MEAN_STD normalisation divides by std |
| Action → state lag | 4 frames (80 ms) | action is a position *target*, not the next state |
| Idle frames | 0.2 % | pauses in demos can stall frame-by-frame policies |
| Task phases (gripper edges) | grasp 3.1 ± 0.6 s, handover 6.0 ± 0.7 s, release 6.4 ± 0.7 s | defines failure categories for eval analysis; 1/50 demos never releases within 8 s |

Gripper convention: high = open, low = closed; episodes start closed.

## 2. Train

```bash
python scripts/train.py --config_path=configs/act_transfer_cube.json
tensorboard --logdir outputs/train
```

Any `lerobot-train` flag can override the config, e.g. `--steps=5000 --output_dir=outputs/train/x`.

LeRobot only supports wandb, so `scripts/train.py` swaps its `WandBLogger` for
`aloha_act_eval.tb_logger.TensorBoardLogger`, which has the same interface. LeRobot itself is
unmodified. Logged: `train/loss` = `l1_loss` + kl_weight × `kld_loss`, grad norm, lr, timings,
and `eval/pc_success` / rewards at every eval.

Throughput on an RTX 5060 Ti: ~10 steps/s at batch 8 → 100k steps ≈ 2.8 h, plus evals.

## 3. Eval / 4. Analysis

_Next._

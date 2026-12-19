# e2e-robot-skill-pipeline

From human demonstrations to a robot skill running on TensorRT: data, training, closed-loop
evaluation in simulation, and quantisation, for two kinds of policy, built on
[LeRobot](https://github.com/huggingface/lerobot) 0.4.4 and the [LIBERO](https://libero-project.github.io/)
benchmark (a simulated Franka Panda arm in MuJoCo).

```
LIBERO demos ──► choose tasks and demos ──► train ──► evaluate in the simulator ──► ONNX ──► TensorRT FP16 / INT8 ──► evaluate again
```

## 1. Overview

The project answers two questions.

**1. One specialist per task, or one generalist for all tasks?**
- **ACT** (Action Chunking with Transformers): a small model (34M parameters) trained from scratch.
  We trained one specialist per task, 8 in total.
- **SmolVLA**: a vision-language-action model (~400M parameters) pretrained on community robot data.
  We fine-tuned one generalist on the same demos of all 8 tasks. A written instruction tells it which task to do.

Both see exactly the same demonstrations and are judged the same way: success in the simulator over
50 episodes per task, with a 95% confidence interval and the stage at which each failure happened.

| | ACT: 8 specialists | SmolVLA: 1 generalist |
|---|---|---|
| Success, 8 tasks × 50 episodes | **371/400 (93%)** | 342/400 (86%) |
| Training | 8 × ~27 min | ~14 h |
| One prediction on TensorRT (RTX 5060 Ti) | 0.6 ms (INT8) | 20.6 ms (FP16) |

**2. What does it take to deploy these models on a small GPU?** Both were exported to ONNX and compiled
with TensorRT at lower precision: FP16 (16-bit floats) and INT8 (8-bit integers). Every engine was then
checked twice: offline against the original model's actions, and again in closed loop in the simulator.
Closed-loop success did not drop for either model (ACT INT8 373/400, SmolVLA FP16 348/400). Getting
there needed five fixes; four were silent numerical errors with no crash or warning (section 5).

### Setting up the environment

Tested on Ubuntu with one RTX 5060 Ti 16 GB, CUDA 12.8.

```bash
conda env create -f environment.yml        # Python 3.10, ffmpeg, this repo in editable mode
conda activate aloha-act
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128   # CUDA 12.8 build (Blackwell GPUs)
pip install -r requirements.lock.txt       # exact versions: LeRobot, LIBERO, robosuite, TensorRT, ModelOpt
python -m skill_pipeline.data              # smoke test: downloads the dataset numbers, prints one training sample
```

The dataset and the SmolVLA base weights download from the Hugging Face Hub on first use. The env sets
`MUJOCO_GL=egl`, so the simulator renders without a display. Run every command from the repository root.

```
configs/        every training and profiling setting, as JSON
src/skill_pipeline/
    data/  train/  evaluation/  deploy/    one package per stage; deploy/ has act.py and smolvla.py
scripts/        command-line entry points, same four stages
tests/          the dataset ↔ simulator task mapping
docs/media/     the demo GIFs shown below
```

## 2. Dataset

**LIBERO** has 4 suites of 10 tasks each. Every task has about 50 human demonstrations, recorded by
teleoperation. We use the LeRobot copy, [`lerobot/libero`](https://huggingface.co/datasets/lerobot/libero):
1,693 demos and 273k frames at 10 frames per second.

| Suite | What varies | Demos | Mean length (frames) |
|---|---|---|---|
| spatial | the same objects in different arrangements | 432 | 123 |
| object | which object to pick | 454 | 148 |
| goal | the same scene, different goals | 428 | 122 |
| 10 (long) | two-step tasks | 379 | 268 |

What a model sees and outputs, at every frame:

| Field | Shape | Meaning |
|---|---|---|
| `observation.images.image` | 3 × 256 × 256 | scene camera |
| `observation.images.image2` | 3 × 256 × 256 | wrist camera |
| `observation.state` | 8 | hand position and orientation, gripper opening |
| `action` | 7 | hand motion (6) and gripper open/close (1) |
| `task` | text | the instruction, e.g. "put the bowl on the stove" |

Each task has two ids: the dataset's `task_index` (used in training) and the simulator's (suite, task
number) (used in evaluation). A wrong mapping would quietly train on one task and test on another, so
[src/skill_pipeline/tasks.py](src/skill_pipeline/tasks.py) holds the mapping, and
[tests/test_tasks.py](tests/test_tasks.py) checks all 40 entries against the simulator.

**Why these 8 tasks.** Two per suite, and each pair tests one ability. Every task has at least 41 demos.

| Pair | Tasks | Tests |
|---|---|---|
| goal | `goal_bowl_stove`, `goal_bowl_plate` | language: same scene and object, only the target word differs |
| spatial | `spatial_between`, `spatial_next_ramekin` | spatial wording: both instructions mention the same ramekin |
| object | `object_cream_cheese`, `object_butter` | recognising one of two similar small boxes |
| long | `long_stove_moka`, `long_soup_cheese` | two steps in a row (turn a knob, then pick and place; or two pick-and-places) |

```bash
python scripts/data/explain_libero.py --suite goal     # guided tour of one suite, with plots
python scripts/train/train_libero.py --list-tasks      # the 8 tasks with both ids
```

## 3. Training

All settings of a run are in one JSON file under [configs/libero/](configs/libero/). The code adds no
hidden defaults: a missing or misspelled key stops the run with an error. Keys starting with `_` are
comments. Command-line options override a few fields (`--tasks`, `--n-demos`, `--seed`, `--steps`, `--out`).

| Section | Holds |
|---|---|
| `experiment` | which tasks, how many demos per task (`null` = all), the seed |
| `train` | steps, batch size, data-loading workers, gradient clipping, logging and checkpoint interval |
| `policy` | `type` (`act` or `smolvla`), the model's settings, its optimizer |

Two policy settings matter most. `chunk_size` is how many future actions the model predicts at once.
`n_action_steps` is how many of them the robot executes before the model predicts again; it is used
only in evaluation and can be changed without retraining.

### 3a. ACT specialists

[configs/libero/act_specialist.json](configs/libero/act_specialist.json): trained from scratch, with an
ImageNet-pretrained ResNet-18 for the cameras. 30k steps, batch 8, learning rate 1e-5, chunks of
20 actions. About 27 minutes per task.

```bash
nohup bash scripts/train/train_act_specialists.sh > outputs/train_libero/act_specialists.log 2>&1 &   # all 8, one after another (~3.5 h)
bash scripts/train/train_act_specialists.sh object_butter                                            # one task
tensorboard --logdir outputs/train_libero
```

ACT can execute its chunks in two ways, both chosen at evaluation time:
- **Re-plan every 10 steps:** execute 10 actions, then predict a new chunk.
- **Temporal ensembling:** predict a new chunk at every step, and average all predictions made for
  the current step (weight 0.01, as in the ACT paper).

Neither wins everywhere. `object_butter` scores 80% with re-planning and 52% with ensembling. The final
setting per task is in the results table (section 4).

```bash
CKPT=outputs/train_libero/act_object_butter_alldemos_chunk20_seed0_run2/checkpoints/last/pretrained_model
python scripts/eval/evaluate_libero.py --task object_butter --checkpoint $CKPT --n-action-steps 10 --temporal-ensemble-coeff none  # re-plan every 10
python scripts/eval/evaluate_libero.py --task object_butter --checkpoint $CKPT                                                     # temporal ensembling (ACT default)
```

### 3b. SmolVLA generalist

[configs/libero/smolvla_generalist.json](configs/libero/smolvla_generalist.json): fine-tuned from
`lerobot/smolvla_base` on all 361 demos of the 8 tasks at once.
- **What trains:** the vision-language part stays frozen. Only the small "action expert" (the part
  that produces actions) and the state and action layers train.
- **Schedule:** 60k steps, batch 32, learning rate 1e-4 with warm-up and cosine decay. Every demo frame
  is seen about as often as in the ACT runs.
- **Prediction:** chunks of 50 actions, each made in 10 refinement steps starting from random noise.
  The robot executes 10 actions, then the model predicts again.
- **Cost:** about 14 h, 7.7 GB of GPU memory.

```bash
nohup bash scripts/train/train_smolvla_generalist.sh > outputs/train_libero/smolvla_generalist.log 2>&1 &
bash scripts/eval/evaluate_smolvla_generalist.sh            # the same checkpoint on all 8 tasks, summary table at the end
```

### Evaluation protocol (both models)

- **Episodes:** 50 per task, on LIBERO's 50 fixed starting layouts, so every model faces the same scenes.
- **Time limit:** LIBERO's own per suite: 280 simulator steps for spatial and object, 300 for goal,
  520 for long (20 steps per second).
- **Confidence intervals:** success comes with a 95% Wilson interval. With 50 episodes, 80% means "about
  67–89%".
- **Failure stages:** each failure is labelled by how far it got: *never reached* the object, *not
  lifted*, or *not placed*.
- **Comparing two runs:** two runs on the same layouts are compared layout by layout with an exact
  McNemar test.
- **Outputs:** per-episode CSV, summary JSON and videos in `outputs/demo_libero/`.
- **Stress tests:** `--object-shift 0.05`, `--action-noise 0.05`, `--random-layout`.

## 4. Demo

| Task | ACT | ACT execution | SmolVLA |
|---|---|---|---|
| goal_bowl_stove | 100% (93–100) | ensembling | 96% (87–99) |
| goal_bowl_plate | 100% (93–100) | ensembling | 96% (87–99) |
| spatial_between | 98% (90–100) | ensembling | 86% (74–93) |
| spatial_next_ramekin | 94% (84–98) | ensembling | 80% (67–89) |
| object_cream_cheese | 98% (90–100) | re-plan 10 (chunk 50) | 98% (90–100) |
| object_butter | 80% (67–89) | re-plan 10 | 86% (74–93) |
| long_stove_moka | 92% (81–97) | ensembling | 88% (76–94) |
| long_soup_cheese | 80% (67–89) | ensembling | 54% (40–67) |
| **Total** | **371/400** | | **342/400** |

The generalist is within a few points of the specialists on 5 tasks, behind on both spatial tasks, and
far behind on `long_soup_cheese`, where 17 of its 23 failures reach the object but never lift it. Videos show the scene camera (left) and
the wrist camera (right) at 2× speed.

### 4a. ACT

| Success: turn on the stove, put the moka pot on it | Success: bowl between plate and ramekin → plate |
|---|---|
| ![](docs/media/act_success_long_stove_moka.gif) | ![](docs/media/act_success_spatial_between.gif) |
| **Failure: butter, five grasps, never lifted** | **Failure: soup and cream cheese, second object not placed** |
| ![](docs/media/act_failure_object_butter.gif) | ![](docs/media/act_failure_long_soup_cheese.gif) |

### 4b. SmolVLA

| Success: soup and cream cheese into the basket | Success: bowl on the stove |
|---|---|
| ![](docs/media/smolvla_success_long_soup_cheese.gif) | ![](docs/media/smolvla_success_goal_bowl_stove.gif) |
| **Failure: soup and cream cheese, object not lifted** | **Failure: bowl between plate and ramekin, never reached** |
| ![](docs/media/smolvla_failure_long_soup_cheese.gif) | ![](docs/media/smolvla_failure_spatial_between.gif) |

## 5. Quantisation

Only the neural network goes into TensorRT. Input normalisation, the action queue and the simulator stay
in Python, unchanged. Every engine is checked twice:
- **Offline:** action error against the FP32 model on real frames, plus "gripper flips" (open vs close
  decided differently).
- **Closed loop:** the same 50 layouts per task as the PyTorch run.

### 5a. ACT

**Strategy.** The exported network's layers are split into 10 groups (vision stages, encoder attention,
encoder feed-forward, decoder, action head). A plan names which groups run in INT8; everything else
runs in FP16. The final plan, `int8_planned`, puts INT8 on ResNet stages 1 and 3, the encoder, and
the decoder's cross-attention. The action head and the state input stay FP16.

| | PyTorch FP32 | TensorRT FP16 | TensorRT INT8 (planned) |
|---|---|---|---|
| One prediction | 4.86 ms | 0.71 ms | 0.62 ms |
| Executed-action error vs FP32 | – | 0.0007 | 0.010 |
| Closed loop, 8 tasks | 371/400 | – | 373/400 |

Closed-loop success per task, same 50 layouts and execution setting for both. p is the paired
(McNemar) test: below 0.05 would mean a real difference.

| Task | PyTorch FP32 | TensorRT INT8 | p |
|---|---|---|---|
| goal_bowl_stove | 50/50 | 50/50 | 1.00 |
| goal_bowl_plate | 50/50 | 50/50 | 1.00 |
| spatial_between | 49/50 | 49/50 | 1.00 |
| spatial_next_ramekin | 47/50 | 46/50 | 1.00 |
| object_cream_cheese | 49/50 | 49/50 | 1.00 |
| object_butter | 40/50 | 41/50 | 1.00 |
| long_stove_moka | 46/50 | 47/50 | 1.00 |
| long_soup_cheese | 40/50 | 41/50 | 1.00 |
| **Total** | **371/400** | **373/400** | **0.77** |

**Challenges.**
1. **Wrong FP16 attention kernel.** In FP16, TensorRT replaced the decoder's cross-attention (one query per
   predicted action, looking at 130 image and state tokens) with a fused kernel that computed it wrongly: 90%
   relative error. onnxruntime ran the same FP16 file correctly, which pointed to the kernel, not the
   model. *Fix:* keep that one block in FP32. TensorRT then cannot use the faulty kernel. Cost: ~2% of the compute.
2. **Wrong INT8 attention kernel.** INT8 markers on the attention's internal products (query × key,
   weights × value) let TensorRT fuse the whole attention into one INT8 kernel. That kernel was also
   wrong on this GPU: action error 0.29–0.70, against 0.02 for the same file in onnxruntime. *Fix:*
   quantise only the layers that have weights. Attention products stay FP16. Error drops to 0.003 for
   those blocks.
3. **Skipped layers.** The quantisation tool skipped every attention projection. At batch 1 they look
   like matrix-vector products, but they are full 130 × 512 × 512 matrix products. *Fix:* turn off
   that detection.

```bash
python scripts/deploy/export_act_onnx.py --checkpoint $CKPT                          # ONNX + parity check vs PyTorch
python scripts/deploy/quantise_act.py --export-dir outputs/deploy/<run>_<step> --plans fp16 int8_planned
bash scripts/deploy/quantise_act_specialists.sh                                      # export, quantise, evaluate every specialist
python scripts/eval/evaluate_libero.py --task object_butter --checkpoint $CKPT --n-action-steps 10 \
    --temporal-ensemble-coeff none --engine outputs/deploy/<run>_<step>/int8_planned/act_int8_planned.engine
```

### 5b. SmolVLA

**Strategy.** Profiling came first:

```bash
python scripts/deploy/profile_torch_network.py --config configs/deploy/profile_smolvla.json --batch-size 32
```

- **Batch 1:** one prediction takes about 145 ms with the profiler attached (122.7 ms without it) and launches about 56,000 small GPU operations, one
  at a time. Speed is set by the number of operations, not by arithmetic. A TensorRT engine fuses them
  into far fewer, larger ones.
- **Batch 32:** here the arithmetic itself shows up. The vision encoder does 54% of it, the action
  expert 34%, the language layers 11%.

One prediction is a loop, so the model is exported as two networks:
- a **prefix** network, which reads images, instruction and state once per prediction;
- an **expert step**, run 10 times to turn noise into the action chunk.

The loop itself stays in Python. Both networks currently run in FP16.

| | PyTorch bf16 (as trained) | TensorRT FP16 |
|---|---|---|
| One prediction | 122.7 ms | 20.6 ms (6×) |
| Executed-action error vs FP32 | 0.0053 | 0.0034 |
| Closed loop, 8 tasks | 342/400 | 348/400 (no significant difference, p = 0.38) |

Closed-loop success per task, same 50 layouts and starting conditions for both:

| Task | PyTorch bf16 | TensorRT FP16 | p |
|---|---|---|---|
| goal_bowl_stove | 48/50 | 47/50 | 1.00 |
| goal_bowl_plate | 48/50 | 49/50 | 1.00 |
| spatial_between | 43/50 | 47/50 | 0.22 |
| spatial_next_ramekin | 40/50 | 43/50 | 0.45 |
| object_cream_cheese | 49/50 | 48/50 | 1.00 |
| object_butter | 43/50 | 42/50 | 1.00 |
| long_stove_moka | 44/50 | 46/50 | 0.50 |
| long_soup_cheese | 27/50 | 26/50 | 1.00 |
| **Total** | **342/400** | **348/400** | **0.38** |

**Challenges.** Both bugs were silent: no crash, no warning, only wrong numbers.
1. **Image patches in the wrong place.** The vision encoder computes each image patch's position with a
   formula whose rounding depends on the number format. The model was trained in bf16. In FP32 (the
   export) every patch moved by one row and one column. *Fix:* compute the positions once, as bf16
   does, and use those in the exported model.
2. **FP16 overflow in the language layers.** Image tokens enter the language layers with values up to
   ~3,000. The normalisation layer squares them (~100,000), above FP16's maximum of 65,504. The result
   is infinity, and every image token is lost. bf16 has a much larger range, so training never hit
   this. *Fix:* keep those normalisation layers in FP32: 217 small operations, almost no compute.

```bash
bash scripts/deploy/quantise_smolvla_generalist.sh     # ONNX export, FP16 engines, closed loop on all 8 tasks
python scripts/eval/compare_runs.py                     # PyTorch vs TensorRT, layout by layout, with the McNemar p-value
```

## 6. Next steps

1. **Jetson Orin Nano deployment.** TensorRT engines are tied to the GPU they were built on, so they
   are rebuilt on the Jetson. Then measure latency and memory within its 8 GB, which the CPU and GPU
   share. Finally, run the simulator on the desktop with the policy on the Jetson, and repeat the
   closed-loop evaluation.
2. **Mixed-precision SmolVLA.** Put the vision encoder (54% of the compute) in INT8 first, then the
   action expert. The language normalisation layers stay FP32. As for ACT, a plan is kept only if
   closed-loop success holds.
3. **Docker images for this repo.** Two images, so neither setup has to be repeated by hand:
   - **Training and evaluation** (desktop GPU): CUDA, the pinned packages, LIBERO and headless
     rendering, for training, closed-loop evaluation and the ONNX export.
   - **Jetson Orin Nano deployment**: built on NVIDIA's Jetson base image, with only what runs the
     policy: TensorRT, the pre- and post-processing and the engine builder. No training code and no
     simulator.
4. **Why quantised models sometimes do better.** On some tasks the TensorRT model solved more episodes
   than the original: ACT 371 → 373 (butter, moka, soup + cheese), SmolVLA 342 → 348 (mostly the two
   spatial tasks). No single gain is statistically significant (lowest p = 0.22), so the first
   question is whether this is noise or a real effect:
   - Repeat PyTorch and TensorRT runs with more starting conditions per layout, to see whether the
     gains hold up.
   - Compare the episodes that flipped, layout by layout: grasp attempts, failure stage, trajectory.
   - Add random noise of the same size as the quantisation error to the PyTorch actions. If that gives
     the same gains, the cause is small perturbations in general, not reduced precision.
5. **Writing tests.** Today there is one test file (`tests/test_tasks.py`), and pytest is not yet in
   the environment. Add pytest, then cover the parts that fail silently: config loading, demo and
   frame selection, the action-error and statistics functions, and ONNX-vs-PyTorch parity on a few
   frames. Run them on every pull request.

---

Author: **Abdullah Al Safi** ([@Porosh014](https://github.com/Porosh014))

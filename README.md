# e2e-robot-skill-pipeline

The full path from human demonstrations to a validated, deployable robot skill, for
imitation-learned manipulation policies in MuJoCo simulation, built on
[LeRobot](https://github.com/huggingface/lerobot) 0.4.4.

```
inspect data → choose demos → train → closed-loop evaluation → stress tests → ONNX / TensorRT → report
```

The policy is [ACT](https://arxiv.org/abs/2304.13705) (Action Chunking with Transformers), trained
as one specialist per task on 8 tasks from the [LIBERO](https://libero-project.github.io/) benchmark
(a Franka Panda arm with a scene camera and a wrist camera). Every policy is judged by **closed-loop
success in the simulator, with a 95% confidence interval and a failure stage for each episode**,
never by training loss alone.

## Results

ACT specialists trained on all demos of each task (about 40–50 per task), 30k steps, 50 evaluation
episodes on LIBERO's fixed starting layouts.

| Task | What it stresses | Success | 95% CI | Execution |
|---|---|---|---|---|
| goal_bowl_stove | language: same scene, target "stove" | 100% | 93–100% | chunk 20, temporal ensembling |
| goal_bowl_plate | language: same scene, target "plate" | 100% | 93–100% | chunk 20, temporal ensembling |
| spatial_between | spatial grounding | 98% | 90–100% | chunk 20, temporal ensembling |
| spatial_next_ramekin | spatial grounding | 94% | 84–98% | chunk 20, temporal ensembling |
| object_cream_cheese | object recognition (small box) | 98% | 90–100% | chunk 50, 10 steps per prediction |
| object_butter | object recognition (small box) | 80% | 67–89% | chunk 20, 10 steps per prediction |
| long_stove_moka | long horizon: knob, then pick and place | 92% | 81–97% | chunk 20, temporal ensembling |
| long_soup_cheese | long horizon: two pick-and-places | 80% | 67–89% | chunk 20, temporal ensembling |

Two findings worth knowing:

- **Execution settings matter as much as training.** The same object_butter checkpoint scores 80%
  when it executes 10 actions per prediction and 52% (CI 39–65%) with temporal ensembling.
- **Deployment has to be validated in closed loop.** object_cream_cheese: PyTorch 98% (90–100%),
  TensorRT FP16 90% (79–96%), INT8 on planned layers 90% (79–96%), INT8 everywhere 86% (74–93%).
- **SmolVLA in TensorRT FP16: 6× faster, same success.** 20.7 vs 123.8 ms per prediction (PyTorch
  bf16); closed loop 348/400 vs 342/400 on the same layouts (McNemar p = 0.38). It needed two fixes:
  the vision encoder's patch positions depend on the number format (FP32 shifts them by one row and
  column), and the language layers' RMSNorm overflows FP16 on image tokens (kept in FP32).

Failures of the weakest task, long_soup_cheese, are mostly reaching errors: in 5 of 10 failures the
hand stops about 4.5 cm from the soup can (1.4 cm in successful episodes) and closes on air.

## Setup

```bash
conda env create -f environment.yml          # python 3.10, ffmpeg, this repo in editable mode
conda activate aloha-act                     # env name kept from the project's first phase
pip install -r requirements.lock.txt         # exact versions: LeRobot, LIBERO, robosuite, TensorRT, ModelOpt
```

`requirements.lock.txt` pins every package of the working environment. torch must be the CUDA 12.8
build (supports Blackwell GPUs, sm_120); the file's header has the install line. The env sets
`MUJOCO_GL=egl` for headless rendering. Developed on one RTX 5060 Ti 16 GB.

## Layout

The code is split by pipeline stage. `src/` holds the reusable code, `scripts/` the command-line
entry points, and both use the same four stages.

```
configs/libero/              training configs (act_specialist.json, smolvla_generalist.json): every setting in one JSON
configs/deploy/              profiling configs (which checkpoint, which sections to time)
src/skill_pipeline/          reusable code (import name: skill_pipeline)
    tasks.py                   the 8 experiment tasks, with dataset and simulator ids   (shared)
    checkpoints.py             save and load trained policies                           (shared)
    utils.py                   small helpers                                            (shared)
    data/                      1. demonstrations -> training data
        libero.py                the lerobot/libero dataset as tables and arrays
        torch_dataset.py         demo subsets and the torch Dataset training reads
    train/                     2. training
        config.py                read and check the JSON run config (policy type: act or smolvla)
        loop.py                  the training loop shared by every policy
        act.py                   ACT specialist (one task): model from scratch, optimizer
        smolvla.py               SmolVLA generalist (all tasks): pretrained model, optimizer, lr schedule
    evaluation/                3. closed-loop evaluation in the LIBERO simulator
        sim.py                   scenes, scene variations, observation -> policy input
        rollout.py               one episode with statistics and a failure stage
        metrics.py               success-rate confidence intervals, paired McNemar test
    deploy/                    4. deployment
        export.py                the network as plain tensors for ONNX, real test inputs
        precision.py             layer groups and INT8 / FP16 / FP32 plans
        smolvla_export.py        SmolVLA as two networks (prefix once, expert step x10) + the loop
        smolvla_precision.py     SmolVLA precision plans and the parts kept in FP32
        trt_engine.py            build and run TensorRT engines (ACT and SmolVLA)
        profiling.py             time named sections of a PyTorch network
scripts/data/, train/, eval/, deploy/   one script per step (below)
scripts/report/              builds the HTML results report from outputs/
docs/                        tutorials written while learning (ACT, quantisation, TensorRT)
outputs/                     data reports, checkpoints, evaluations, engines (gitignored)
```

Import rules: `train` never imports `evaluation` or `deploy`, so training needs neither the simulator
nor TensorRT. Only `evaluation` imports LIBERO and robosuite; only `deploy` imports TensorRT.

## Workflow

Run from the project root, in order.

```bash
# 1. look at the data
python scripts/data/explain_libero.py --suite goal     # guided tour of a LIBERO suite
python scripts/data/parse_libero.py                    # check task ids, write the 10/25/all demo splits
python scripts/data/build_dataset.py                   # what a training sample contains
python -m skill_pipeline.data                          # smallest example of tasks + data together

# 2. train (the config file picks the model)
python scripts/train/train_libero.py --list-tasks
python scripts/train/train_libero.py --config configs/libero/act_specialist.json --tasks object_butter   # ACT specialist
nohup bash scripts/train/train_smolvla_generalist.sh > outputs/train_libero/smolvla_generalist.log 2>&1 &  # SmolVLA, all 8 tasks, ~14 h
tensorboard --logdir outputs/train_libero

# 3. evaluate in closed loop: success rate with CI, failure stage per episode, videos
python scripts/eval/evaluate_libero.py --task object_butter \
    --checkpoint outputs/train_libero/<run>/checkpoints/last/pretrained_model --m 50 --n 3
#    ACT: temporal ensembling (0.01) is the default; --temporal-ensemble-coeff none for chunked execution
#    SmolVLA: executes --n-action-steps per prediction (config: 10); it has no temporal ensembling
#    SmolVLA generalist on all 8 tasks (same checkpoint, one instruction per task) + summary table:
bash scripts/eval/evaluate_smolvla_generalist.sh
#    stress tests: --object-shift 0.05  --action-noise 0.05  --random-layout
#    results go to outputs/demo_libero/ (folder name kept from before the script was renamed)

# 4. deploy
python scripts/deploy/export_act_onnx.py --checkpoint <.../pretrained_model>      # ONNX + parity check
python scripts/deploy/quantise_act.py --export-dir outputs/deploy/<run>_<step>    # TensorRT FP16 / INT8 engines
bash scripts/deploy/quantise_act_specialists.sh                                     # all ACT specialists + closed loop
python scripts/deploy/profile_torch_network.py --config configs/deploy/profile_smolvla.json [--batch-size 32]
bash scripts/deploy/quantise_smolvla_generalist.sh    # SmolVLA: ONNX export, FP16 engines, closed loop on all 8 tasks
python scripts/eval/compare_runs.py                    # two evaluations layout by layout (default: SmolVLA PyTorch vs TRT FP16)

# 5. report
python scripts/report/extract.py outputs/report/curves.json
python scripts/report/stats.py   outputs/report/stats.json
python scripts/report/build.py   outputs/report             # -> outputs/report/index.html
```

## Background

The project started as ACT on the bimanual ALOHA transfer-cube task (the notebook in
`docs/act_notebook.html` covers that phase). That code is not part of this repository.

## Next

- domain randomisation (lighting, textures, camera, friction, object pose) as stress tests, then in
  training for the tasks that fail most
- SmolVLA INT8: the vision encoder (54% of the arithmetic) first, then the action expert
- Jetson Orin Nano deployment with the simulator in the loop

# Dexify: Dexterous Hand–Object Retargeting Made Easy with a Differentiable World Model

[![Dexify project website](static/project-badge.svg)](https://sanbens.github.io/dexify/) [![Paper on arXiv: 2611.41056](static/arxiv-badge.svg)](https://arxiv.org/abs/2611.41056) [![Dexify dataset on Hugging Face](static/dataset-badge.svg)](https://huggingface.co/datasets/sanbens/Dexify)

Dexify converts human hand–object interactions into physically feasible robot-hand trajectories with a differentiable world model.

![Dexify retargets recorded human hand–object interactions to robot hands.](static/web/paper-teaser.png)

## Overview

- **Differentiable Contact World Model & Dyna-BPTT (`dexify/algo/dyna_bptt.py`, `dexify/models/`)**: learns a contact-aware rigid-body + hand dynamics model over compact object SDF features and trains a PointNet-conditioned policy via imagined backpropagation through time (BPTT) with real + imagined GAE critic targets.
- **Data-Driven Multi-Hand Support (`configs/hands/`)**: supports **XHAND** (18 DoF), **Sharpa Wave** (28 DoF), and **Inspire** (18 DoF with mimic coupling) under a single unified codebase via `HandSpec` YAML files, including virtual left-hand mirroring for shared bimanual policies.
- **Self-Contained Checkpoints & Typed Configs (`dexify/config.py`)**: every run is configured via strongly-typed YAML dataclasses and saved verbatim inside each checkpoint so evaluation reproduces training settings without manual flags.
- **Pluggable Dual Simulation Backends (`dexify/sim/`)**: core training, MDP, models, and evaluation have zero simulator imports and communicate through the `SimBackend` protocol. Ships with both **Isaac Lab 3 + Newton / MuJoCo-Warp** (`--backend isaaclab`) and **UniLab + MuJoCo-Warp** (`--backend unilab`, pure MJCF with no IsaacLab/USD dependency), plus custom backends via `REGISTRY["sim"]`.

## Repository Layout

```text
dexify/
├── configs/
│   ├── hands/              # HandSpec YAMLs (xhand, sharpa, inspire)
│   └── train/              # Paper training recipes (dexify_v1_*.yaml)
├── dexify/
│   ├── algo/               # Dyna-BPTT trainer, EMA, checkpoint I/O
│   ├── core/               # Kinematics, rotations, replay buffer, SimState, NN ops
│   ├── data/               # Manifest & MotionDataset loader, lazy SDF cache, EnvSampler
│   ├── eval/               # Closed-loop evaluator (SR_MT, SR@1.0 obj, SPIDER)
│   ├── mdp/                # Unified 1-/2-hand observations, features, actions, rewards
│   ├── models/             # ContactWorldModel, PointNetPolicy, PrivilegedCritic
│   ├── robots/             # Data-driven HandSpec loader
│   └── sim/                # SimBackend protocol & IsaacLab / UniLab MJWarp adapters
├── scripts/
│   ├── convert_hf_dataset.py  # Convert HF sanbens/Dexify HDF5 release -> motion.pt
│   ├── train.py               # Training entry point
│   └── eval.py                # Evaluation & rollout recording entry point
└── tests/                  # Standalone unit & end-to-end smoke tests
```

## Installation

1. **Install a supported GPU simulation backend**: either **Isaac Lab 3 (with Newton / MuJoCo-Warp)** per the [Isaac Lab documentation](https://isaac-sim.github.io/IsaacLab/) or **UniLab (`unisim` + MuJoCo-Warp)** for pure-MJCF simulation without USD/IsaacLab.
2. **Install `dexify`** in editable mode inside your environment:

```bash
pip install --no-deps --no-build-isolation -e .
```

> **Note:** Core CPU/PyTorch modules and all unit tests run without Isaac Lab or UniLab installed (`torch`, `numpy`, `pyyaml`, `mujoco`, `trimesh`, and `warp-lang` for on-the-fly SDF baking). Either Isaac Lab 3 or UniLab is required for GPU physics rollouts in `scripts/train.py` and `scripts/eval.py`.

## Data Preparation (Hugging Face `sanbens/Dexify`)

The public Hugging Face release ([`sanbens/Dexify`](https://huggingface.co/datasets/sanbens/Dexify)) distributes **11,575 XHAND trajectories (13.26 h)** across the 7 redistributable source datasets (`DexCanvas`, `EgoHOR`, `HOI4D`, `HOT3D`, `HRDexDB`, `OakInk2`, `TACO`) in HDF5 format, together with aligned human references (`<hand>/reference/<Dataset>.h5`), object models (`objects/<Dataset>.tar.gz`), and robot MJCF assets (`xhand/robot/xhand/`).

> **Note:** The HF release covers only the redistributable subsets (excluding non-redistributable datasets such as GRAB and EgoStandard used in the full paper).

Convert a local download of `sanbens/Dexify` into the `DEXIFY_DATA_DIR` layout expected by `MotionDataset` (`h5py` required):

```bash
# 1. Download the HF dataset (or only specific subsets)
huggingface-cli download sanbens/Dexify --repo-type dataset --local-dir /path/to/sanbens-Dexify

# 2. Convert to Dexify motion.pt + unpacked robot/object assets
python scripts/convert_hf_dataset.py \
    --hf-dir /path/to/sanbens-Dexify \
    --out-dir ./data \
    --hand xhand
# Optional: convert a single subset for a quick run, e.g. --datasets TACO --max-clips 100
```

This creates the following `$DEXIFY_DATA_DIR` layout (defaults to `./data`):

```text
$DEXIFY_DATA_DIR/
├── xhand_single/           # xhand_{right,left}[_env].xml & meshes/ (plus xhand_env_usd/ for IsaacLab)
├── hf_xhand/
│   └── motion.pt           # Converted trajectories + aligned human references (bimanual & single-hand)
└── objects/
    └── <Dataset>/<object_id>/
        ├── visual.obj              # Surface mesh (used for FPS keypoints & SDF baking)
        └── mjcf/
            ├── object.xml          # Rigid-body inertial & collision XML
            └── meshes/             # Convex decomposition parts
```

- **UniLab backend (`--backend unilab`)** runs directly on the pure-MJCF robot and object assets produced by `convert_hf_dataset.py` with no USD conversion needed.
- **Isaac Lab backend (`--backend isaaclab`)** additionally expects USD hand assets under `$DEXIFY_DATA_DIR/<hand>_single/<hand>_env_usd/` (convertible from `<hand>_{right,left}_env.xml` via Isaac Lab's MJCF converter) and supports `data.use_obj_assets=false` for standalone `motion.pt` runs.
- Object signed-distance grids (`.sdf_cache/` / `.sdf_pack/`) and FPS surface keypoints (`.kp_cache/`) are computed and cached automatically on first load.

## Training

```bash
export DEXIFY_DATA_DIR=./data

# Train on converted HF dataset with UniLab (pure MJCF) or IsaacLab
python scripts/train.py --config configs/train/dexify_v1_xhand.yaml --backend unilab \
    --override data.manifest=data/hf_xhand/motion.pt
python scripts/train.py --config configs/train/dexify_v1_xhand.yaml --backend isaaclab \
    --override data.manifest=data/hf_xhand/motion.pt data.use_obj_assets=false

# Train on Sharpa Wave or Inspire
python scripts/train.py --config configs/train/dexify_v1_sharpa.yaml
python scripts/train.py --config configs/train/dexify_v1_inspire.yaml

# Override any config field from the command line
python scripts/train.py --config configs/train/dexify_v1_xhand.yaml \
    --override data.manifest=/path/to/motion.pt sim.num_envs=2048 algo.lr=1e-4

# Resume from the latest checkpoint in log_dir
python scripts/train.py --config configs/train/dexify_v1_xhand.yaml --resume auto

# Warm-start finetuning from an existing checkpoint (fresh iteration=0 & optimizers)
python scripts/train.py --config configs/train/dexify_v1_xhand.yaml --init_ckpt /path/to/ckpt.pt
```

## Evaluation

Checkpoints store their full `TrainConfig`, so evaluation automatically restores hand specs, observation normalization, and physics settings:

```bash
python scripts/eval.py \
    --ckpt logs/dexify_v1_xhand/ckpt_040000.pt \
    --motion /path/to/eval_manifest.json \
    --backend isaaclab  # or --backend unilab

# Record closed-loop trajectories to .npz
python scripts/eval.py \
    --ckpt logs/dexify_v1_xhand/ckpt_040000.pt \
    --motion /path/to/eval_manifest.json \
    --record rollout.npz
```

## Verification & Unit Tests

All unit and end-to-end trainer/evaluator smoke tests are completely self-contained (synthetic MJCF hand, object mesh, and trajectories) and require no external dataset:

```bash
python -m unittest discover -s tests -v
```

## Citation

If you use Dexify in your research, please cite our paper:

```bibtex
@misc{wang2026dexify,
  title   = {Dexify: Dexterous Hand--Object Retargeting Made Easy with a Differentiable World Model},
  author  = {Wang, Tenghui and Song, Kaiwen and Ren, Kerui and Yang, Xijie and Wang, Xinzhe and
             Miao, Xingyu and Xiangli, Yuanbo and Lu, Tao and Yu, Mulin and Gao, Feng},
  year    = {2026},
  eprint  = {2611.41056},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url     = {https://arxiv.org/abs/2611.41056}
}
```

## Acknowledgements

Dexify builds on the following projects. We thank their authors for sharing their work.

- [Holiday-Robot/FlashDexRetarget](https://github.com/Holiday-Robot/FlashDexRetarget)
- [zita-ch/supermimic_vibed](https://github.com/zita-ch/supermimic_vibed)
- [HybridRobotics/supermimic](https://github.com/HybridRobotics/supermimic)

## License

Dexify's original code is licensed under the [MIT License](LICENSE). Third-party code remains subject to its original license terms.

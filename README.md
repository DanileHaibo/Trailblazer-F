<div align="center">

# Trailblazer-F

**Speculative Action-Flow Inference for Autonomous Driving World-Action Models**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?logo=python&logoColor=white)](#installation)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-EE4C2C.svg?logo=pytorch&logoColor=white)](#installation)
[![Benchmark](https://img.shields.io/badge/Benchmark-NAVSIM%20v1-1f6feb.svg)](https://github.com/autonomousvision/navsim/tree/v1.1)

<img src="assets/method_overview.png" width="100%" alt="Trailblazer-F overview">

</div>

## What we do

Driving world-action models plan by iteratively denoising an $8\times3$ waypoint state, and every update waits for the previous one. Trailblazer-F breaks that chain:

1. A lightweight MLP **drafter** proposes the remaining denoising path in one forward pass.
2. The **frozen target** verifies all candidates in one batched forward pass.
3. Only the **consecutive passing prefix** is accepted; at the first rejection the target-corrected state is committed and the target finishes the rollout.

The target weights, architecture, solver and noise schedule stay untouched. Each backbone has its own frozen drafter in `checkpoints/`.

## How it works

**(a) Offline.** Run the frozen target on `navtrain` with its native 10 steps and record the 11-state trace $X_0,\dots,X_{10}$. Given an anchor $k$, a two-layer MLP takes the scene context, the flattened anchor state and a 10-D one-hot step index, and emits 10 span-specific endpoints. Supervision is a masked MSE over valid spans only.

**(b) Draft.** One drafter call covers every remaining span. Candidate states follow analytically from the known schedule,

$$
\widetilde{X}_{k+h}=\frac{\sigma_{k+h}}{\sigma_k}X_k+\Big(1-\frac{\sigma_{k+h}}{\sigma_k}\Big)\hat{A}_{k,h}.
$$

**(c) Verify.** Predecessors are stacked along the batch dimension. The target runs once and returns all velocity fields; each gives a solver-aligned one-step correction

$$
C_j=\widetilde{X}_{j-1}+\Delta t_{j-1}\,v_\theta(\widetilde{X}_{j-1},t_{j-1}).
$$

**(d) Accept.** For every candidate and every waypoint $r$,

$$
d_{j,r}=\sqrt{\tfrac{1}{3}\sum_{q=1}^{3}\big(\widetilde{X}_{k+j}[r,q]-C_{k+j}[r,q]\big)^2},
\qquad
\text{pass}_j=\mathbb{1}\Big[\max_r d_{j,r}<\epsilon\Big].
$$

Only the consecutive passing prefix is kept. Thresholds live in `configs/main.json`.

---

## Installation

Use separate environments for SimWAM and DriveWAM. All commands run from this repository root.

### 1. Fetch pinned upstreams

```bash
python scripts/setup_upstreams.py --destination third_party
```

### 2. SimWAM environment

```bash
conda create -n tb-simwam python=3.10 -y
conda activate tb-simwam
python -m pip install -r third_party/SimWAM/requirements.txt
python -m pip install -e third_party/SimWAM/navsim --no-deps
python -m pip install -e third_party/SimWAM --no-deps
python -m pip install -e . --no-deps
```

### 3. DriveWAM environment

```bash
conda env create -f third_party/DriveWAM/environment.yml -n tb-drivewam
conda activate tb-drivewam
python -m pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install flash-attn==2.8.3 --no-build-isolation
python -m pip install -e third_party/SimWAM/navsim --no-deps
python -m pip install -e . --no-deps
```

### 4. Target weights

```bash
python -m pip install huggingface_hub
python scripts/download_weights.py --model simwam  --destination weights/simwam
python scripts/download_weights.py --model drivewam --destination weights/drivewam
```

- SimWAM: [H-EmbodVis/SimWAM](https://huggingface.co/H-EmbodVis/SimWAM)
- DriveWAM: [chenchenshi/DriveWAM](https://huggingface.co/chenchenshi/DriveWAM)
- Wan2.2 / tokenizer / LingBot-VA base: see the upstream READMEs linked above

Draft checkpoints already ship in `checkpoints/`.

### 5. NAVSIM v1 data

Follow the [official NAVSIM v1.1 instructions](https://github.com/autonomousvision/navsim/tree/v1.1). Then:

```bash
export OPENSCENE_DATA_ROOT="$PWD/data/navsim"
export NUPLAN_MAPS_ROOT="$OPENSCENE_DATA_ROOT/maps"
export NUPLAN_MAP_VERSION=nuplan-maps-v1.0
export TRAILBLAZER_ROOT="$PWD"

conda activate tb-simwam
python third_party/SimWAM/navsim/navsim/planning/script/run_metric_caching.py \
  train_test_split=navtest cache.cache_path="$OPENSCENE_DATA_ROOT/navtest_metric_cache"
```

---

## Run

### Smoke test

```bash
conda activate tb-simwam
CUDA_VISIBLE_DEVICES=0 trailblazer-f infer --model simwam --scope quality \
  --upstream third_party/SimWAM --weights weights/simwam \
  --data "$OPENSCENE_DATA_ROOT" --limit 1 --output outputs-smoke
```

### Quality

```bash
conda activate tb-simwam
CUDA_VISIBLE_DEVICES=0 trailblazer-f infer --model simwam --scope quality \
  --upstream third_party/SimWAM --weights weights/simwam \
  --data "$OPENSCENE_DATA_ROOT" --output outputs
trailblazer-f score --model simwam --scope quality --upstream third_party/SimWAM \
  --metric-cache "$OPENSCENE_DATA_ROOT/navtest_metric_cache" --output outputs

conda activate tb-drivewam
CUDA_VISIBLE_DEVICES=0 trailblazer-f infer --model drivewam --scope quality \
  --upstream third_party/DriveWAM --weights weights/drivewam/navsim \
  --base-weights weights/drivewam/base --data "$OPENSCENE_DATA_ROOT" --output outputs

conda activate tb-simwam
trailblazer-f score --model drivewam --scope quality --upstream third_party/SimWAM \
  --metric-cache "$OPENSCENE_DATA_ROOT/navtest_metric_cache" --output outputs
```

### Latency

Run on an exclusive GPU.

```bash
conda activate tb-simwam
CUDA_VISIBLE_DEVICES=0 trailblazer-f infer --model simwam --scope latency \
  --upstream third_party/SimWAM --weights weights/simwam \
  --data "$OPENSCENE_DATA_ROOT" --output outputs

conda activate tb-drivewam
CUDA_VISIBLE_DEVICES=0 trailblazer-f infer --model drivewam --scope latency \
  --upstream third_party/DriveWAM --weights weights/drivewam/navsim \
  --base-weights weights/drivewam/base --data "$OPENSCENE_DATA_ROOT" --output outputs

trailblazer-f aggregate --output outputs
```

`outputs/main.csv` is produced from your own runs. `--method both` (default) runs native sampling and Trailblazer-F under the same seed.

### Sanity checks

```bash
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -v
trailblazer-f --help
```

## Citation

```bibtex
@article{hu2026trailblazerf,
  title   = {Trailblazer-F: Speculative Action-Flow Inference for
             Autonomous Driving},
  author  = {Hu, Haibo and Huang, Lianming and Li, Qiao and
             Guan, Nan and Xue, Chun Jason},
  journal = {arXiv preprint},
  year    = {2026}
}
```

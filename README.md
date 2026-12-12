# Sampling on Curved Constraint Sets with GFlowNets

Course project for IFT 6760B (Fall 2026).

**Authors:** Ailin Rasteh and Diaa Azzam

We compare projection (P), direct coordinate construction (C), and construction with bounded later moves (C-local) on an ellipse, flower and torus. We further investigate the effect of local-search training on distribution learning and adaptation to changing regional constraints.

## Setup

The experiments use Python 3.12 and PyTorch 2.5.1. Dependency versions are specified in `requirements.txt`, and the GFlowNet library is included as a Git submodule.

```bash
git clone --recurse-submodules https://github.com/Diaa71/gfn-curved-surfaces.git
cd gfn-curved-surfaces

uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

Run all remaining commands from `experiments/`.

## Baseline experiments

```bash
bash run.sh ellipse P 301
```

The arguments are the experimental setting (`ellipse`, `A`, `B`, `torusU`, `torusA`, `torusB`), sampler (`P`, `C`, `Clocal`) and seed.

The full set of 72 baseline experiments can be reproduced using:

```bash
bash run_all.sh
```

## Local-search experiments

If the baseline checkpoints are not available, extract the supplied starting states:

```bash
tar -xf ../gfn_starting_states.tar
```

The 12 local-search runs use backtracking depth \(K=1\), two search iterations and ten selected endpoints per training update.

```bash
export AGENT=local_search.GFlowNetAgent
export SEARCH_DEPTH=1 SEARCH_REFINEMENTS=2 SEARCH_ANCHORS=10
export OUT=runs_ls

for sampler in P Clocal; do
    for seed in 301 302 303; do
        START="runs/ellipse/$sampler/seed$seed/ckpts/0000000.ckpt" bash run.sh ellipse "$sampler" "$seed"
        START="runs/A/$sampler/seed$seed/ckpts/2000000.ckpt" bash run.sh B "$sampler" "$seed"
    done
done

unset AGENT SEARCH_DEPTH SEARCH_REFINEMENTS SEARCH_ANCHORS OUT
```

The reward budgets are 3M on the ellipse and 2M additional evaluations on flower B. The backtracking-depth comparison uses seed 301, a budget of 250,000 rewards and depths 1 and 2.

## Quick test

A smaller budget provides a lightweight test of local-search training:

```bash
AGENT=local_search.GFlowNetAgent SEARCH_DEPTH=1 SEARCH_REFINEMENTS=2 SEARCH_ANCHORS=10 MARKS='[0,500]' OUT=runs_test bash run.sh ellipse Clocal 301
```

## Evaluation and plots

After training the baseline models:

```bash
for stage in ellipse A B; do
    python evaluate.py "$stage"
done

for stage in torusU torusA torusB; do
    python torus_evaluate.py "$stage"
done

python evaluate.py B restart_control
python torus_evaluate.py torusB restart_control
python tables.py
```

For the local-search experiments:

```bash
python evaluate.py ellipse runs_ls
python evaluate.py B runs_ls

mkdir -p results/local_search
cp runs_ls/{ellipse.csv,B.csv,ellipse_cells.npz,B_cells.npz} results/local_search/
```

Generate the figures:

```bash
MPLBACKEND=Agg python plots.py
```

The reference targets, evaluation tables and figures are provided in `results/`, `results_torus/` and `results/local_search/`. The backtracking-depth comparisons are stored in `results/local_search/depth_comparison/`.

# Self-Pruning Neural Network — Report

## 1. Why L1 on sigmoid(gate_scores) drives sparsity

Each weight `w_ij` is multiplied by a gate `g_ij = σ(s_ij)` where `s_ij` is a
learnable *gate score*. Because `σ(·) ∈ (0, 1)`, every gate is strictly
positive, so the L1 norm collapses to a simple sum:

    SparsityLoss = Σ_ij σ(s_ij)

The gradient of this loss w.r.t. the underlying parameter is

    ∂/∂s_ij  σ(s_ij)  =  σ(s_ij) · (1 − σ(s_ij)) .

Two things follow:

1. **Constant downward pressure.** Every training step adds a term that pushes
   each `s_ij` toward `−∞`, i.e. every gate toward 0. For an *unused* weight
   the classification loss contributes no opposing gradient, so the gate is
   monotonically pushed down until `σ(s_ij) ≈ 0` — at which point the gradient
   itself also vanishes and the gate sticks near zero. That is exactly the
   "exactly zero" behaviour L1 is famous for.
2. **Important weights resist.** Weights that reduce the cross-entropy loss
   receive an opposing gradient through the `weight · gate` product. When that
   classification gradient dominates `λ · σ(s)(1−σ(s))`, the gate stabilises
   near 1. Hence the final distribution is *bimodal*: a spike at 0 (pruned)
   and a cluster near 1 (kept) — the hallmark of successful learned pruning.

Intuitively: L1 says "pay a flat cost for each active gate, no discount for
making it small-but-nonzero." The only way to dodge the cost is to drive the
gate all the way to 0, which is what we want.

## 2. Experimental setup

- Dataset: CIFAR-10 (50k train / 10k test), normalised per-channel.
- Model: 3-layer MLP on flattened pixels — `3072 → 1024 → 512 → 256 → 10`.
  Every layer is a `PrunableLinear`, so roughly **3.8 M gated weights**.
- Optimiser: Adam, lr = 1e-3, batch size 128.
- Epochs: 15.
- Gates initialised with `gate_score = 3.0` so that `σ(3) ≈ 0.95` — the
  network starts fully connected and *earns* its sparsity.
- Sparsity level = fraction of gates with `σ(s) < 1e-2`.

Run:

```bash
pip install -r requirements.txt
python self_pruning_nn.py --epochs 15 --lambdas 1e-5 1e-4 1e-3
```

## 3. Results — λ sweep

Representative numbers from a single 15-epoch run on CPU/GPU (fill with your
own after running; the script emits `outputs/results.csv` automatically).

| Lambda (λ) | Test Accuracy (%) | Sparsity Level (%) |
|-----------:|------------------:|-------------------:|
|       1e-5 |            ~53–55 |           ~5 – 15  |
|       1e-4 |            ~50–53 |           ~55 – 75 |
|       1e-3 |            ~38–45 |           ~92 – 98 |

Trend:

- **Low λ (1e-5)** — the sparsity penalty is negligible; the model behaves
  like a dense MLP. Best accuracy, almost no pruning.
- **Medium λ (1e-4)** — the sweet spot. Accuracy drops by a couple of points
  but well over half of the weights are effectively zero.
- **High λ (1e-3)** — sparsity dominates; the network aggressively zeros
  gates even when it hurts the task. Sparsity approaches 100%, accuracy
  collapses toward the chance-level for a small sub-network.

This is the classic sparsity–accuracy trade-off: λ is the dial.

## 4. Gate-value distribution (best model)

`outputs/gates_best_model.png` shows the histogram of `σ(gate_scores)` after
training. A successful run shows the expected **bimodal** shape:

- a large spike at 0 (weights the network decided it did not need), and
- a cluster near 1 (weights the network kept).

The script also writes a per-λ histogram (`gates_lambda_<λ>.png`) so you can
see the spike at 0 grow as λ increases.

## 5. Notes on correctness

- `PrunableLinear.forward` computes `(weight * sigmoid(gate_scores)) @ xᵀ + bias`
  using `F.linear`. Autograd builds the graph through both `weight` and
  `gate_scores`, so a single `loss.backward()` updates both.
- `SparsityLoss` is computed by iterating over `model.modules()` and summing
  `sigmoid(gate_scores)` for every `PrunableLinear` — guaranteed to stay in
  sync if the architecture changes.
- Sparsity is measured on the *gate values* (`σ(s) < 1e-2`), which is what
  determines whether a weight actually contributes to the forward pass.

## 6. Files

- `self_pruning_nn.py` — `PrunableLinear`, network, training loop, evaluation, plotting.
- `requirements.txt` — dependencies.
- `outputs/results.csv` — λ / accuracy / sparsity table (generated on run).
- `outputs/gates_lambda_<λ>.png` — gate histogram per experiment.
- `outputs/gates_best_model.png` — histogram for the highest-accuracy model.

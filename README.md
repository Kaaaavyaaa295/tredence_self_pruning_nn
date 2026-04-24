# Self-Pruning Neural Network (Tredence case study)

A feed-forward classifier for CIFAR-10 whose weights are gated by a learnable
`sigmoid(gate_score)`. An L1 penalty on those gates, added to the
cross-entropy loss, lets the network prune itself during training — no
post-hoc pruning step.

See [REPORT.md](REPORT.md) for the explanation, results, and gate histogram.

## Quick start

```bash
pip install -r requirements.txt
python self_pruning_nn.py --epochs 15 --lambdas 1e-5 1e-4 1e-3
```

Outputs (per-λ histogram, best-model histogram, CSV) land in `./outputs/`.

## Structure

- `self_pruning_nn.py` — `PrunableLinear`, the MLP, training / eval loop, plots.
- `REPORT.md` — short report (L1-sparsity rationale, results table, analysis).
- `requirements.txt` — dependencies.

## CLI flags

| Flag           | Default            | Meaning                              |
|----------------|--------------------|--------------------------------------|
| `--epochs`     | `15`               | Training epochs per λ.               |
| `--batch_size` | `128`              |                                      |
| `--lr`         | `1e-3`             | Adam learning rate.                  |
| `--lambdas`    | `1e-5 1e-4 1e-3`   | λ values to sweep.                   |
| `--data_dir`   | `./data`           | CIFAR-10 download path.              |
| `--out_dir`    | `./outputs`        | Where plots and CSV are written.     |
| `--seed`       | `0`                |                                      |

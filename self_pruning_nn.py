"""
Self-Pruning Neural Network on CIFAR-10.

Each weight is paired with a learnable gate_score. The effective weight used in
the forward pass is weight * sigmoid(gate_score). An L1 penalty on the gates
(added to the cross-entropy loss) pushes most gates toward 0 during training,
producing a sparse network without a separate post-training pruning step.

Usage:
    python self_pruning_nn.py --epochs 15 --lambdas 1e-5 1e-4 1e-3
"""

import argparse
import math
import os

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader


# ----------------------------------------------------------------------------
# Part 1: The "Prunable" Linear Layer
# ----------------------------------------------------------------------------
class PrunableLinear(nn.Module):
    """Linear layer whose weights are gated by sigmoid(gate_scores).

    gate_scores is a learnable parameter of the same shape as weight. The
    forward pass applies: y = (weight * sigmoid(gate_scores)) @ x^T + bias.
    Gradients flow to both `weight` and `gate_scores` automatically because
    sigmoid and element-wise multiplication are differentiable.
    """

    def __init__(self, in_features: int, out_features: int, gate_init: float = 3.0):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        # gate_init=3.0 -> sigmoid(3) ~ 0.953, so gates start almost fully open.
        # This lets the network learn a useful function before sparsity kicks in.
        self.gate_scores = nn.Parameter(torch.full((out_features, in_features), gate_init))

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        fan_in = self.in_features
        bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
        nn.init.uniform_(self.bias, -bound, bound)

    def gates(self) -> torch.Tensor:
        return torch.sigmoid(self.gate_scores)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pruned_weight = self.weight * torch.sigmoid(self.gate_scores)
        return F.linear(x, pruned_weight, self.bias)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}"


# ----------------------------------------------------------------------------
# The network
# ----------------------------------------------------------------------------
class SelfPruningMLP(nn.Module):
    """3-hidden-layer MLP over flattened CIFAR-10 images, all prunable."""

    def __init__(self, input_dim: int = 3 * 32 * 32, hidden_dims=(1024, 512, 256), num_classes: int = 10):
        super().__init__()
        dims = [input_dim, *hidden_dims]
        self.hidden = nn.ModuleList(
            [PrunableLinear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)]
        )
        self.classifier = PrunableLinear(dims[-1], num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        for layer in self.hidden:
            x = F.relu(layer(x))
        return self.classifier(x)

    # ------- Part 2: sparsity regularization --------
    def sparsity_loss(self) -> torch.Tensor:
        """L1 norm of sigmoid(gate_scores) summed across all prunable layers."""
        total = torch.zeros((), device=next(self.parameters()).device)
        for m in self.modules():
            if isinstance(m, PrunableLinear):
                total = total + torch.sigmoid(m.gate_scores).sum()
        return total

    # ------- diagnostics --------
    @torch.no_grad()
    def collect_gates(self) -> torch.Tensor:
        chunks = []
        for m in self.modules():
            if isinstance(m, PrunableLinear):
                chunks.append(torch.sigmoid(m.gate_scores).detach().flatten().cpu())
        return torch.cat(chunks)

    @torch.no_grad()
    def sparsity_level(self, threshold: float = 1e-2) -> float:
        gates = self.collect_gates()
        return 100.0 * (gates < threshold).float().mean().item()


# ----------------------------------------------------------------------------
# Part 3: Training and evaluation
# ----------------------------------------------------------------------------
def train_one_epoch(model, loader, optimizer, criterion, lam, device):
    model.train()
    total_loss, total_cls, total_sp, correct, seen = 0.0, 0.0, 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        cls_loss = criterion(logits, y)
        sp_loss = model.sparsity_loss()
        loss = cls_loss + lam * sp_loss
        loss.backward()
        optimizer.step()

        bs = x.size(0)
        total_loss += loss.item() * bs
        total_cls += cls_loss.item() * bs
        total_sp += sp_loss.item() * bs
        correct += (logits.argmax(1) == y).sum().item()
        seen += bs
    return {
        "loss": total_loss / seen,
        "cls_loss": total_cls / seen,
        "sp_loss": total_sp / seen,
        "acc": correct / seen,
    }


@torch.no_grad()
def evaluate(model, loader, device) -> float:
    model.eval()
    correct, seen = 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        correct += (logits.argmax(1) == y).sum().item()
        seen += x.size(0)
    return correct / seen


def get_loaders(data_dir: str, batch_size: int):
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ]
    )
    train_set = torchvision.datasets.CIFAR10(data_dir, train=True, download=True, transform=transform)
    test_set = torchvision.datasets.CIFAR10(data_dir, train=False, download=True, transform=transform)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=512, shuffle=False, num_workers=2, pin_memory=True)
    return train_loader, test_loader


def run_experiment(lam, epochs, train_loader, test_loader, device, lr):
    model = SelfPruningMLP().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
        stats = train_one_epoch(model, train_loader, optimizer, criterion, lam, device)
        sp_level = model.sparsity_level()
        print(
            f"[λ={lam:.0e}] epoch {epoch:02d}/{epochs} "
            f"loss={stats['loss']:.4f} cls={stats['cls_loss']:.4f} "
            f"sp={stats['sp_loss']:.1f} train_acc={stats['acc']*100:5.2f}% "
            f"sparsity={sp_level:5.2f}%"
        )

    test_acc = evaluate(model, test_loader, device)
    final_sparsity = model.sparsity_level()
    gates = model.collect_gates()
    return {"lam": lam, "test_acc": test_acc * 100.0, "sparsity": final_sparsity, "gates": gates, "model": model}


def plot_gate_distribution(gates: torch.Tensor, lam: float, out_path: str) -> None:
    plt.figure(figsize=(8, 5))
    plt.hist(gates.numpy(), bins=100, color="steelblue", edgecolor="black")
    plt.title(f"Gate-value distribution after training (λ={lam:.0e})")
    plt.xlabel("Gate value = sigmoid(gate_score)")
    plt.ylabel("Count (log scale)")
    plt.yscale("log")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
    print(f"Saved {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--lambdas", type=float, nargs="+", default=[1e-5, 1e-4, 1e-3])
    parser.add_argument("--out_dir", type=str, default="./outputs")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, test_loader = get_loaders(args.data_dir, args.batch_size)

    results = []
    for lam in args.lambdas:
        print(f"\n=== Training with λ = {lam:.0e} ===")
        r = run_experiment(lam, args.epochs, train_loader, test_loader, device, args.lr)
        print(f"λ={lam:.0e}  test_acc={r['test_acc']:.2f}%  sparsity={r['sparsity']:.2f}%")
        results.append(r)
        plot_gate_distribution(r["gates"], r["lam"], os.path.join(args.out_dir, f"gates_lambda_{lam:.0e}.png"))

    # Best model = highest test accuracy; plot its gate distribution separately.
    best = max(results, key=lambda r: r["test_acc"])
    plot_gate_distribution(best["gates"], best["lam"], os.path.join(args.out_dir, "gates_best_model.png"))

    # Print summary table.
    print("\n=== Summary ===")
    header = f"{'Lambda':>10} | {'Test Acc (%)':>12} | {'Sparsity (%)':>12}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(f"{r['lam']:>10.0e} | {r['test_acc']:>12.2f} | {r['sparsity']:>12.2f}")

    # Write CSV for the report.
    csv_path = os.path.join(args.out_dir, "results.csv")
    with open(csv_path, "w") as f:
        f.write("lambda,test_accuracy_pct,sparsity_pct\n")
        for r in results:
            f.write(f"{r['lam']:.0e},{r['test_acc']:.2f},{r['sparsity']:.2f}\n")
    print(f"Saved {csv_path}")


if __name__ == "__main__":
    main()

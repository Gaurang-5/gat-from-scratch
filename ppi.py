"""Train the inductive GAT from section 3.3 on disjoint PPI graphs."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, pstdev

import torch
import torch.nn.functional as F


def train_batch(model, batch, optimizer):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(batch.x, batch.edge_index)
    loss = F.binary_cross_entropy_with_logits(logits, batch.y)
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite training loss")
    loss.backward()
    optimizer.step()
    return loss.item()


@torch.no_grad()
def evaluate(model, batches, device):
    """Pool decisions across nodes and labels before computing micro-F1."""
    model.eval()
    total_loss = 0.0
    size = tp = predicted = positive = 0
    for batch in batches:
        batch = batch.to(device)
        logits = model(batch.x, batch.edge_index)
        total_loss += F.binary_cross_entropy_with_logits(logits, batch.y, reduction="sum").item()
        size += batch.y.numel()
        # A logit above zero means a sigmoid probability above 0.5.
        guess, truth = logits > 0, batch.y.bool()
        tp += (guess & truth).sum().item()
        predicted += guess.sum().item()
        positive += truth.sum().item()
    if not size or not math.isfinite(total_loss):
        raise ValueError("Evaluation requires a nonempty split with finite loss")
    return total_loss / size, 2 * tp / max(1, predicted + positive)


class Validation:
    """Track both early stopping signals and select by F1, then lower loss."""

    def __init__(self):
        self.best_f1 = -1.0
        self.min_loss = self.checkpoint_loss = math.inf
        self.stale = 0

    def update(self, model, epoch, loss, f1):
        improved = loss < self.min_loss or f1 > self.best_f1
        self.stale = 0 if improved else self.stale + 1
        self.min_loss = min(loss, self.min_loss)
        if (f1, -loss) > (self.best_f1, -self.checkpoint_loss):
            self.best_f1, self.checkpoint_loss = f1, loss
            self.epoch = epoch
            self.weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def run(args, seed):
    from torch_geometric.loader import DataLoader

    from gat import PPIGAT
    from ppi_data import load_ppi

    def loader(split):
        return DataLoader(load_ppi(args.root)[split], batch_size=2, shuffle=split == "train")

    torch.manual_seed(seed)
    train = loader("train")
    model = PPIGAT().to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    if args.smoke:
        batch = next(iter(train)).to(args.device)
        loss = train_batch(model, batch, optimizer)
        return {"seed": seed, "graphs": batch.num_graphs, "nodes": batch.num_nodes,
                "optimizer_steps": 1, "train_loss": loss}

    valid = loader("val")
    state = Validation()
    for epoch in range(1, args.epochs + 1):
        for batch in train:
            train_batch(model, batch.to(args.device), optimizer)
        loss, f1 = evaluate(model, valid, args.device)
        state.update(model, epoch, loss, f1)
        if epoch == 1 or epoch % 10 == 0:
            print(f"seed={seed} epoch={epoch} val_loss={loss:.5f} val_micro_f1={f1:.5f}", flush=True)
        if state.stale >= args.patience:
            break

    model.load_state_dict(state.weights)
    _, test_f1 = evaluate(model, loader("test"), args.device)
    return {"seed": seed, "epochs": epoch, "best_epoch": state.epoch,
            "validation_micro_f1": state.best_f1, "validation_loss": state.checkpoint_loss,
            "test_micro_f1": test_f1}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--smoke", action="store_true", help="Run one training batch per seed only")
    args = parser.parse_args()
    if min(args.epochs, args.patience) < 1:
        parser.error("Epoch limit and patience must be positive")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Provide distinct seeds")

    runs = [run(args, seed) for seed in args.seeds]
    report = {"dataset": "PPI", "torch": torch.__version__, "device": args.device,
              "smoke": args.smoke, "runs": runs}
    if not args.smoke:
        scores = [r["test_micro_f1"] for r in runs]
        report.update(max_epochs=args.epochs, patience=args.patience,
                      mean_test_micro_f1=mean(scores), std_test_micro_f1=pstdev(scores))
    text = json.dumps(report, indent=2, allow_nan=False)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

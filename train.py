"""Run the original GAT on the public Planetoid citation splits."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from statistics import mean, pstdev

import torch
from torch.nn import functional as F
import torch_geometric
from torch_geometric.datasets import Planetoid
from torch_geometric.transforms import NormalizeFeatures

from gat import CitationGAT


class CitationData(Planetoid):
    url = ("https://raw.githubusercontent.com/kimiyoung/planetoid/"
           "af6abf468a772cc055bec88c52e4d6f51b7c37e3/data")


@dataclass(frozen=True)
class Config:
    heads: int = 1
    lr: float = 0.005
    l2: float = 0.0005


CONFIGS = {"Cora": Config(), "CiteSeer": Config(), "PubMed": Config(8, 0.01, 0.001)}


def load_graph(name, root, device):
    dataset = CitationData(str(root), name, split="public", transform=NormalizeFeatures())
    graph = dataset[0]
    masks = torch.stack([graph.train_mask, graph.val_mask, graph.test_mask])
    if masks.sum(0).max() != 1 or masks.sum(1).tolist() != [20 * dataset.num_classes, 500, 1000]:
        raise ValueError("Expected disjoint public Planetoid splits")
    graph.x = graph.x.to_sparse().coalesce()
    return graph.to(device), dataset.num_classes


@torch.no_grad()
def evaluate(model, graph, mask):
    model.eval()
    logits = model(graph.x, graph.edge_index)[mask]
    truth = graph.y[mask]
    return F.cross_entropy(logits, truth).item(), (logits.argmax(1) == truth).sum().item()


@torch.no_grad()
def example_attention(model, graph):
    """Show all incoming edges of the first node, including its own loop."""
    model.eval()
    _, (edges, weights) = model.hidden(graph.x, graph.edge_index, return_attention=True)
    keep = edges[1] == 0
    return {"target": 0, "sources": edges[0, keep].tolist(), "heads": weights[keep].T.tolist()}


def train(graph, classes, config, seed, epochs, patience):
    torch.manual_seed(seed)
    model = CitationGAT(graph.x.size(1), classes, config.heads).to(graph.x.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.l2)
    best = (-1, -float("inf"))
    min_loss = float("inf")
    stale = 0
    trace = []
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(graph.x, graph.edge_index)
        loss = F.cross_entropy(logits[graph.train_mask], graph.y[graph.train_mask])
        if not torch.isfinite(loss):
            raise FloatingPointError("Training loss is not finite")
        loss.backward()
        optimizer.step()
        val_loss, correct = evaluate(model, graph, graph.val_mask)
        if epoch == 1 or epoch % 10 == 0:
            trace.append([epoch, round(loss.item(), 6), round(val_loss, 6), correct])

        # Stop only after both signals stall. Break accuracy ties using lower loss.
        improved = correct > best[0] or val_loss < min_loss
        stale = 0 if improved else stale + 1
        min_loss = min(val_loss, min_loss)
        if (correct, -val_loss) > best:
            best = (correct, -val_loss)
            best_epoch = epoch
            weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if stale >= patience:
            break

    model.load_state_dict(weights)
    _, hits = evaluate(model, graph, graph.test_mask)
    result = dict(seed=seed, epochs=epoch, best_epoch=best_epoch,
                  validation_accuracy=best[0] / int(graph.val_mask.sum()), validation_loss=-best[1],
                  test_correct=hits, test_accuracy=hits / int(graph.test_mask.sum()), trace=trace)
    return result, model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=CONFIGS, default="Cora")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--save", type=Path, help="Optional directory for selected model weights")
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.threads) < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use distinct seeds and positive epochs, patience and threads")
    torch.set_num_threads(args.threads)
    graph, classes = load_graph(args.dataset, args.root, args.device)
    config = CONFIGS[args.dataset]
    runs = []
    report = dict(dataset=args.dataset, torch=torch.__version__, pyg=torch_geometric.__version__,
                  device=args.device, threads=args.threads, nodes=graph.num_nodes,
                  features=graph.x.size(1), classes=classes, edges_before_loops=graph.num_edges,
                  train=int(graph.train_mask.sum()), validation=int(graph.val_mask.sum()),
                  test=int(graph.test_mask.sum()), max_epochs=args.epochs, patience=args.patience,
                  config=asdict(config), trace_fields=["epoch", "train_loss", "val_loss", "val_correct"],
                  runs=runs)
    for seed in args.seeds:
        run, model = train(graph, classes, config, seed, args.epochs, args.patience)
        if not runs:
            report["first_run_attention"] = example_attention(model, graph)
        runs.append(run)
        if args.save:
            args.save.mkdir(parents=True, exist_ok=True)
            torch.save(model.cpu().state_dict(), args.save / f"{args.dataset}-{seed}.pt")
        scores = [r["test_accuracy"] for r in runs]
        report.update(mean_accuracy=mean(scores), std_accuracy=pstdev(scores))
        print(f"{args.dataset} seed={seed} trained={run['epochs']} selected={run['best_epoch']} "
              f"test={run['test_accuracy']:.2%}", flush=True)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Mean accuracy {mean(scores):.2%}, population SD {pstdev(scores):.2%}")


if __name__ == "__main__":
    main()

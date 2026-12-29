<p align="center">
  <img src="assets/cover.svg" width="100%" alt="Graph Attention Networks. A PyTorch implementation of the original ICLR 2018 paper.">
</p>

<p align="center">
  <a href="https://gaurang-bhatia-portfolio.vercel.app/#project/gat"><b>Interactive demo</b></a> &nbsp; · &nbsp;
  <a href="https://arxiv.org/abs/1710.10903"><b>Original paper</b></a> &nbsp; · &nbsp;
  <a href="gat.py"><b>Attention layer</b></a> &nbsp; · &nbsp;
  <a href="#run-it-locally"><b>Quick start</b></a> &nbsp; · &nbsp;
  <a href="results"><b>Experiment logs</b></a>
</p>

How much should a paper's neighbors influence its predicted topic? A graph attention network learns a separate weight for each incoming edge. This implementation follows **Veličković et al. (ICLR 2018)** from the attention equation to the node classification experiments.

[`gat.py`](gat.py) implements the projections, masked softmax, message aggregation and multi-head layers in plain PyTorch. PyTorch Geometric handles dataset access and graph batching. You can read and run the attention layer with just PyTorch.

## Citation benchmarks

Each row summarizes **five independently initialized runs** on the same public split. The metric is classification accuracy on 1,000 held-out nodes per dataset. Click a dataset to inspect the individual runs.

| Dataset | Nodes | Training labels | Test accuracy, mean ± SD | Paper, Table 2 |
|:--|--:|--:|--:|--:|
| [Cora](results/cora.json) | 2,708 | 140 | **82.58 ± 0.82%** | 83.0 ± 0.7% |
| [CiteSeer](results/citeseer.json) | 3,327 | 120 | **71.52 ± 0.60%** | 72.5 ± 0.7% |
| [PubMed](results/pubmed.json) | 19,717 | 60 | **78.12 ± 0.10%** | 79.0 ± 0.3% |

The closest result was Cora, 0.42 percentage points below the published mean. CiteSeer had the largest gap at 0.98 points. The [paper](https://arxiv.org/pdf/1710.10903) reports 100 runs per citation dataset. These five-run estimates give a smaller sample of initialization and dropout variability.

## Inside one neighborhood

[Switch attention heads in the browser](https://gaurang-bhatia-portfolio.vercel.app/#project/gat) or [follow the model step by step](https://gaurang-bhatia-portfolio.vercel.app/#project/gat/architecture). The demo reads the recorded values below. It runs locally in the browser without training a new model.

Take node 0 in Cora. It has three neighbors. Adding a self-loop gives each attention head four inputs. A uniform weighting would give each input 25%.

![First-layer attention for node 0 across eight heads, measured on Cora with seed 0](assets/attention.svg)

Head 6 gave the node itself **28.07%** of the weight and node 2582 **23.07%**. Head 2 gave node 2582 the largest share instead. Each column sums to 100% before rounding. The colors show deviations from equal weighting. These weights describe one forward pass and do not establish which features caused the prediction.

[Generate the figure](attention_map.py) from the [saved coefficients](results/cora.json) with `python attention_map.py`. No retraining is needed.

## How the implementation works

For an edge from node $j$ to node $i$, the model projects the features of both nodes with the same matrix $W$. Each head computes a scalar score, then normalizes it over the neighborhood of the receiving node.

$$
e_{ij}=\mathrm{LeakyReLU}\left(\mathbf{a}^{\top}[W\mathbf{h}_i \Vert W\mathbf{h}_j]\right), \qquad
\alpha_{ij}=\frac{\exp(e_{ij})}{\sum_{k\in\mathcal N(i)}\exp(e_{ik})}
$$

1. **Build the neighborhood.** Remove existing self-loops and add one per node. A node with no other edges can still pass its own features to the next layer.
2. **Score existing edges.** Split the attention vector into source and destination halves. Compute their dot products once per node, add the two scores for each edge, then apply LeakyReLU with a negative slope of 0.2. This avoids allocating an $N \times N$ attention matrix.
3. **Normalize within each head.** Subtract the largest incoming score for numerical stability. Use `scatter_reduce_` and `index_add_` to compute the softmax by destination.
4. **Combine messages.** Sum the projected neighbor features weighted by $\alpha_{ij}$. Concatenate hidden heads and apply ELU. Average output heads to get class logits.

| Setting | Cora and CiteSeer | PubMed | PPI |
|:--|:--|:--|:--|
| Hidden layers | 8 heads × 8 features | 8 heads × 8 features | 2 layers of 4 heads × 256 features |
| Output heads | 1 | 8 | 6 |
| Optimizer | Adam, 0.005 | Adam, 0.01 | Adam, 0.005 |
| L2 penalty | 0.0005 | 0.001 | None |
| Feature and attention dropout | 0.6 | 0.6 | None |
| Objective | Cross-entropy | Cross-entropy | Binary cross-entropy with logits |

### What counts as a held-out example?

**Citation networks.** The model sees the whole graph and all node features during training. Only the training labels enter the loss. Each public [Planetoid](https://github.com/kimiyoung/planetoid/tree/af6abf468a772cc055bec88c52e4d6f51b7c37e3/data) split provides 20 labels per class and 500 validation nodes. Input features are row-normalized.

**PPI.** The model learns on 20 graphs, uses two others for validation and predicts 121 labels per node on two unseen graphs. A skip connection carries the first hidden representation around the middle layer. [Preprocessing](ppi_data.py) uses the [Stanford GraphSAGE archive](https://snap.stanford.edu/graphsage/) and fits feature scaling on training nodes alone. The [training loop](ppi.py) batches two graphs at a time and pools label decisions across both test graphs for micro-F1.

The [five-epoch CPU pilot](results/ppi-pilot.json) reached **0.5272 test micro-F1** on 5,524 nodes with seed 0. This short run tested the full training and evaluation pipeline. The paper's PPI result averages ten runs trained with early stopping, so the two scores are not directly comparable.

**Checkpoint selection.** The training limit is 1,000 epochs. Training stops after 100 epochs without a new best validation score or a new minimum validation loss. The selected checkpoint has the highest validation accuracy or micro-F1, with lower loss breaking ties. Only then does the runner evaluate the test split.

## Run it locally

Tested on CPU with Python 3.13 and PyTorch 2.8. The first run downloads data into `data/`. To run the unit tests alone, no dataset download is needed.

```bash
git clone https://github.com/Gaurang-5/gat-from-scratch.git
cd gat-from-scratch
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -v
python train.py --dataset Cora --seeds 0 --output runs/cora.json
```

<details>
<summary><b>Repeat all 15 citation runs</b></summary>

```bash
python train.py --dataset Cora     --seeds 0 1 2 3 4 --output runs/cora.json
python train.py --dataset CiteSeer --seeds 0 1 2 3 4 --output runs/citeseer.json
python train.py --dataset PubMed   --seeds 0 1 2 3 4 --output runs/pubmed.json
python attention_map.py runs/cora.json --output runs/attention.svg
```

Each report records the splits, settings, best epoch, training and validation history, and test accuracy for each seed. The standard deviation uses the population convention. Add `--save checkpoints` to keep the selected weights or `--device cuda` to use a CUDA GPU. Different platforms can produce slightly different results.

</details>

<details>
<summary><b>Run the PPI experiment</b></summary>

```bash
# Check one training batch without evaluating the test graphs.
python ppi.py --smoke

# Short CPU pilot.
OMP_NUM_THREADS=2 python ppi.py --epochs 5 --seeds 0 --output runs/ppi-pilot.json

# Paper-scale run on a CUDA device. This requires considerably more time and memory.
python ppi.py --device cuda --seeds 0 1 2 3 4 5 6 7 8 9 --output runs/ppi.json
```

</details>

## Checks and references

- [Layer tests](test_gat.py) compare sparse attention weights, outputs and gradients against a separate dense calculation on a small directed graph. They also check isolated nodes, repeated self-loops, permutation equivariance and large attention scores.
- [Citation tests](test_train.py) change the test labels on a small graph and verify that training and checkpoint selection stay identical.
- [PPI tests](test_ppi.py) check split preparation, feature scaling, pooled micro-F1 and checkpoint selection.
- Petar Veličković, Guillem Cucurull, Arantxa Casanova, Adriana Romero, Pietro Liò and Yoshua Bengio. [Graph Attention Networks](https://arxiv.org/abs/1710.10903), ICLR 2018. The authors provide their [TensorFlow code](https://github.com/PetarV-/GAT) and [PPI preparation](https://github.com/PetarV-/GAT/blob/master/utils/process_ppi.py).

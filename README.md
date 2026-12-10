# glnn_TopoAE++

The project tests adding graph position codes to the GLNN student's input and adding a topology penalty to the student's training loss. The original GLNN code is in `glnn_topology/original_glnn`. [GLNN source](https://github.com/snap-research/graphless-neural-networks/tree/80d0f8ea66ad49b27336f9c02691ca16a6dc1dd2)

## Setup

Use Linux, Python 3.11 and a C++17 compiler. Run from the extracted project folder.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
export DGLBACKEND=pytorch OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m glnn_topology.additions.topology.native
```

The data commands below download datasets from a fixed release. Use `--data` to point to another data folder. With CUDA PyTorch, use `--device cuda:0` for the student. Each run trains fresh models. Use `--out` to keep runs in separate folders.

## Position codes

Hold out 20% of the test nodes. On the remaining graph, draw fixed anchor sets as in P-GNN. With `n` observed nodes, use `L = floor(log2(n))` levels and `2L` sets per level. At level `i`, include each node with probability `2^-i` and redraw empty sets. For each node, record the hop distance to the closest member of each set. Use the largest finite distance plus one for unreachable entries and divide all entries by that same value. [P-GNN paper](https://proceedings.mlr.press/v97/you19b/you19b.pdf#page=5)

The autoencoder follows the TopoAE++ layer order, with widths `input → 256 → 128 → code → 128 → 256 → input`. Each hidden layer uses Linear → ReLU → BatchNorm. The code layer is linear. [TopoAE++ encoder source](https://github.com/MClemot/TopologicalAutoencodersPlusPlus/blob/main/ttk-tcdr/core/base/topologicallyConstrainedDimensionReduction/DimensionReductionModel.cpp#L6-L36)

Both autoencoders start from the same weights and train for 3,000 steps with batches of 128 nodes. TopoAE++ adds a loss for matching code distances to graph hop distances. The student takes the code alongside the node features. The code for an unseen node is the average code of observed neighbors, or a zero vector for a node without observed neighbors. Each seed shares a frozen GraphSAGE teacher across arms. Validation picks the code scale and checkpoint.

```bash
python -m glnn_topology.additions.prepare_data --position
python -m glnn_topology.additions.pgnn --benchmark --dataset cora --device cpu
python -m glnn_topology.additions.pgnn --device cpu
```

The full run covers Cora, CiteSeer, PubMed, Amazon Computers and Amazon Photo over ten seeds. Output goes to `runs/pgnn-paper-64d/`. Use `--code-width 128` for 128 features or `--seeds 0` for one seed. The benchmark runs three encoder steps and three student epochs.

For walk-built 64D groups, use the same command with `--walk-groups`. Both autoencoders collect 128 distinct observed nodes per step from five-step walks, starting each walk at a uniformly drawn observed node. Output goes to `runs/pgnn-paper-64d-walk-groups/`.

```bash
python -m glnn_topology.additions.pgnn --walk-groups --device cpu
```

## Student loss

The student loss run adds a hop-distance loss to the student's first hidden layer and compares plain GLNN, H₀, the TopoAE++ cascade and an all-pairs loss. Validation picks the loss weight and checkpoint. Test labels are held out until scoring.

```bash
python -m glnn_topology.additions.prepare_data
python -m glnn_topology.additions.run --preflight
python -m glnn_topology.additions.run --benchmark --dataset cora --device cpu
python -m glnn_topology.additions.run --device cpu
```

The full run covers Cora, CiteSeer and PubMed over ten seeds. Output goes to `runs/transductive/`.

## Results

### Position codes on Cora, CiteSeer, PubMed and Amazon

Mean unseen-node accuracy (%) over 30 seeds at 64D. The last column gives the paired gain over plain AE in percentage points and the standard error.

| Dataset | Plain AE | PCA | True-hop TopoAE++ | Gain over plain AE |
| --- | ---: | ---: | ---: | ---: |
| Cora | 78.74 | 79.50 | 79.59 | +0.85 ± 0.31 |
| CiteSeer | 70.76 | 70.63 | 69.99 | −0.76 ± 0.48 |
| PubMed | 75.47 | 75.65 | 75.62 | +0.14 ± 0.08 |
| Amazon Computers | 81.77 | 82.97 | 82.88 | +1.11 ± 0.16 |
| Amazon Photo | 91.51 | 92.20 | 92.43 | +0.92 ± 0.15 |
| Mean | 79.65 | 80.19 | 80.10 | +0.45 ± 0.14 |

### Arxiv position codes

Mean test accuracy (%) over three seeds. **All test nodes** is the accuracy on the combined set of observed and unseen test nodes.

| GLNN input | Code width | Unseen test nodes | Observed test nodes | All test nodes |
| --- | ---: | ---: | ---: | ---: |
| Node features | — | 61.29 | 68.16 | 66.79 |
| Plain AE | 64 | 64.96 | 68.84 | 68.06 |
| PCA | 64 | 68.48 | 70.44 | 70.05 |
| Shuffled-hop TopoAE++ | 64 | 66.25 | 69.98 | 69.24 |
| True-hop TopoAE++ | 64 | 68.27 | 70.49 | 70.05 |
| Plain AE | 128 | 65.45 | 68.17 | 67.63 |
| PCA | 128 | 68.92 | 70.83 | 70.45 |
| True-hop TopoAE++ | 128 | 68.88 | 70.69 | 70.33 |

### Walk-built groups on Arxiv

Across all 8 seeds, 64D TopoAE++ with 128 observed nodes per walk-built group scored 68.72% on unseen test nodes, compared with 68.14% for PCA-64. The paired gain was 0.57 ± 0.15 percentage points, with 7 wins.

Across all 8 seeds, 64D TopoAE++ with 256 observed nodes per walk-built group scored 69.26% on unseen test nodes, compared with 67.99% for PCA-64. The paired gain was 1.27 ± 0.17 percentage points, with 8 wins.

### Transductive student loss

Mean test accuracy (%) over ten seeds.

| Dataset | Teacher | Plain GLNN | H₀ | TopoAE++ | All pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cora | 80.37 | 80.14 | 79.84 | 79.94 | 79.87 |
| CiteSeer | 70.20 | 70.75 | 70.53 | 70.10 | 70.54 |
| PubMed | 75.74 | 76.68 | 76.75 | 76.59 | 76.62 |

Per-seed scores and full reports are in `results/`.

## Papers

- Shichang Zhang, Yozen Liu, Yizhou Sun, and Neil Shah. *Graph-less Neural Networks: Teaching Old MLPs New Tricks via Distillation*. ICLR 2022. [GLNN paper](https://arxiv.org/abs/2110.08727)
- Michael Moor, Max Horn, Bastian Rieck, and Karsten Borgwardt. *Topological Autoencoders*. ICML 2020. [TopoAE paper](https://proceedings.mlr.press/v119/moor20a.html)
- Mattéo Clémot, Julie Digne, and Julien Tierny. *Topological Autoencoders++: Fast and Accurate Cycle-Aware Dimensionality Reduction*. IEEE TVCG, 2026. [TopoAE++ paper](https://arxiv.org/abs/2502.20215)

The document includes materials generated with TTK (the Topology ToolKit), developed by CNRS, Sorbonne Université and contributors. [The Topology ToolKit](https://doi.org/10.1109/TVCG.2017.2743938)

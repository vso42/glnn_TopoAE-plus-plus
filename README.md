# GLNN with a topology loss

This experiment adds a topology penalty to the GLNN student's distillation loss. The GraphSAGE teacher and the two-layer MLP student use the released models. The student takes the original node features at training and inference.

## Code

- [Original GLNN](glnn_topology/original_glnn/) contains the released model, training, and data files used for the comparison. The source revision is [`80d0f8e`](https://github.com/snap-research/graphless-neural-networks/tree/80d0f8ea66ad49b27336f9c02691ca16a6dc1dd2).
- [Additions](glnn_topology/additions/) contains the [student update](glnn_topology/additions/training.py), [hop-distance batches](glnn_topology/additions/topology_batches.py), and separate [H₀](glnn_topology/additions/topology/h0_loss.py) and [H₁](glnn_topology/additions/topology/h1_loss.py) loss definitions.

Each soft-label update minimizes

\[
L = \operatorname{KL}(p_{\mathrm{teacher}}\Vert p_{\mathrm{student}}) + \lambda T(H).
\]

\(H\) is the 128-dimensional affine hidden output before ReLU and dropout. The penalty uses a separate batch of 128 nodes. It compares Euclidean distances in \(H\) with hop distances on the symmetrized graph. Both distances share the hop diameter as their divisor.

| Arm | Pairs in the penalty |
| --- | --- |
| Plain GLNN | None |
| TopoAE H₀ | The MSTs of the hop and embedding distances |
| TopoAE++ | The two MSTs, input births, deaths and strict cascade edges, and embedding births and deaths |
| All pairs | Every unordered pair in the same node batch |

The [shared distance-error calculation](glnn_topology/additions/topology/objectives.py) gives each edge family its mean squared error. TopoAE++ applies it to the H₀ and H₁ families together. The all-pairs arm uses it to test whether choosing pairs by topology helps.

## Run

Use Linux, Python 3.11, and a C++17 compiler. Run these commands from the repository root for a CPU setup.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m glnn_topology.additions.topology.native
python -m glnn_topology.additions.prepare_data
export DGLBACKEND=pytorch OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m glnn_topology.additions.run --preflight
```

The data command retrieves Cora, CiteSeer, and PubMed from the [pinned CPF data revision](https://github.com/BUPT-GAMMA/CPF/tree/389c01aaf238689ee7b1e5aba127842341e123b6/data) and checks their SHA-256 hashes. Pass `--data` to the runner to use a different data directory.

```bash
python -m glnn_topology.additions.run --benchmark --dataset cora --device cpu
python -m glnn_topology.additions.run --device cpu
```

The benchmark trains for three epochs and records validation timings. The full command evaluates all ten seeds. With CUDA PyTorch, use `--device cuda:0` for the student. The archived run used PyTorch 2.8.0 with CUDA 12.9 and DGL 1.1.3. New runs write to `runs/transductive/` by default. PubMed's uint16 hop cache uses about 742 MiB.

## Evaluation

The largest connected component and the released CPF splits are used for each citation dataset. Each seed selects 20 training nodes and 30 validation nodes per class. The rest are test nodes. This is transductive, so test-node inputs and graph edges are available during training. Test labels are masked until scoring.

Within each seed, all arms share the split, frozen teacher, initial student weights, and topology node sequence. Teacher and student checkpoints use validation accuracy with a 200-epoch limit and patience of 50. Each penalized arm selects \(\lambda\) from \(\{0.01, 0.1, 1\}\) on that seed's validation accuracy, with ties going to the lower coefficient. The runner records those choices before loading the selected checkpoints for test evaluation.

## Archived results

Mean test accuracy in percent over seeds 0–9. The JSON files include every seed's selected coefficient, validation scores, and test accuracy.

| Dataset | GraphSAGE teacher | Plain GLNN | TopoAE H₀ | TopoAE++ | All pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Cora](results/cora/) | 80.37 | 80.14 | 79.84 | 79.94 | 79.87 |
| [CiteSeer](results/citeseer/) | 70.20 | 70.75 | 70.53 | 70.10 | 70.54 |
| [PubMed](results/pubmed/) | 75.74 | 76.68 | 76.75 | 76.59 | 76.62 |

The largest positive topology change over plain GLNN was H₀'s +0.07 ± 0.11 percentage points on PubMed, using paired standard error. These runs found no clear accuracy gain from the penalty.

The repository includes the [GLNN license](glnn_topology/original_glnn/LICENSE) and [native backend notices](glnn_topology/additions/topology/native/NOTICE.md).

This document includes materials generated with TTK (the Topology ToolKit) which is developed by the CNRS & Sorbonne Universite and its contributors. [The Topology ToolKit](https://doi.org/10.1109/TVCG.2017.2743938)

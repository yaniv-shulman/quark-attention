# City-Networks experiments

City-Networks is an experimental extension of QuARK Attention. The published QuARK comparisons are documented
in the [reproduction guide](reproduction.md).

## Data and split

Use the augmented dataset shipped by PyTorch Geometric 2.7.0. Liang et al. (ICLR 2026), *Towards Quantifying
Long-Range Interactions in Graph Machine Learning*, classify road junctions into ten accessibility classes
from approximate 16-hop local eccentricity. The released augmented tensors concatenate node features with
aggregated edge features. [Paper](https://arxiv.org/abs/2503.09008),
[official implementation](https://github.com/LeonResearch/City-Networks),
[PyG loader](https://pytorch-geometric.readthedocs.io/en/2.7.0/generated/torch_geometric.datasets.CityNetwork.html)

| CLI city | Nodes | Road edges | Directed entries in PyG | Train / validation / test |
| --- | ---: | ---: | ---: | ---: |
| `paris` | 114,127 | 182,511 | 365,022 | 11,412 / 11,412 / 91,303 |
| `shanghai` | 183,917 | 262,092 | 524,184 | 18,391 / 18,391 / 147,135 |
| `la` | 240,587 | 341,523 | 683,046 | 24,058 / 24,058 / 192,471 |
| `london` | 568,795 | 756,502 | 1,513,004 | 56,879 / 56,879 / 455,037 |

The loader caches data below the configured data directory at
`datasets/raw/city-networks/1.0/augmented` and reuses the released boolean masks. It checks the expected graph
dimensions, bidirectional edges, finite 37-column features, integer labels from 0 to 9 and a disjoint, exhaustive
10/10/80 partition. Each result records the SHA-256 of the three boolean masks concatenated in training,
validation, test and release node order. The masks are saved in `split_masks.pt`. Model seeds 52, 53, and 54
share those masks. `--split-seed` controls only the synthetic smoke fixture.

Road data attribution is © OpenStreetMap contributors. The OpenStreetMap database is available under ODbL.
Download the processed archives through the PyG loader. The upstream archives and repository listing did
not provide a separate license notice for the derived tensors.
[Dataset provenance](https://arxiv.org/html/2503.09008v3#S2.SS1),
[release files](https://github.com/LeonResearch/City-Networks/tree/main/data),
[OpenStreetMap copyright and license](https://www.openstreetmap.org/copyright)

## Controlled full-graph protocol

Each update or validation pass sees the complete graph in release node order. All methods share the Products-style
projection, single GCN, GELU, two reversible Transformer layers and node readout. City-Networks bypasses BatchNorm
after the GCN so that stage uses the same operations in training and evaluation. Transformer LayerNorm is retained.
The trunk uses hidden size 128, eight heads of width 64, feed-forward width 512 and zero dropout.
Compare runs with the same depth and normalization, since earlier pilots used eight layers and BatchNorm.
The node head emits ten logits for every node. The same 64-token padding convention applies to every method.
For Paris the unpadded and padded lengths are 114,127 and 114,176.

Only training labels enter cross-entropy. QuARK's routing teacher uses unlabeled context from the full graph.
Validation selects the best accuracy checkpoint, and comparison runs evaluate the test split once after restoring
it. Profiling, preliminary and diagnostic runs calculate training and validation metrics.

| Method | Initial settings |
| --- | --- |
| QuARK | Shared routing, global chunk summaries, 10 bits, 64-token chunks with one neighbor each side |
| LSH / Reformer | One hash round, factorized 64 by 64 buckets, same chunk geometry |
| Performer | 266 positive random features per head |
| Linear Transformer | Deterministic ELU+1 features |
| Efficient Attention | Softmax-normalized factorized attention |
| ISAB | 32 inducing points |

QuARK inherits the Products routing loss weight 0.005, auxiliary sample target 1,024, collision temperature 0.25,
router dropout 0.1, gate 0.1, initial uniformity weight 1.0 and target utilization 0.025. The initial controller
interval is **10 training steps** because each City-Networks epoch has one update. The interval, utilization
target and initial uniformity weight are overridable through the runner. Ten steps is a preliminary setting.
Use `--quark-routing-loss-weight` to override the overall routing loss coefficient. In a City-Networks suite,
the launcher applies this option only to QuARK.

AdamW defaults to learning rate 0.001, weight decay 0.00001, gradient clipping 5, FP32 and cosine decay, with
linear warmup over the integer floor of 1% of planned updates. Use `--num-epochs` as the full-graph update
budget and `--validate-every-epochs` for the evaluation cadence. Validation also runs at the final epoch.
The runner exposes `--patience`, `--patience-min-epochs`, `--patience-delta`, `--learning-rate`, and
`--warmup-steps-fraction`. The City-Networks launcher uses 50 epochs of patience for preliminary and diagnostic
runs, measured from the epoch of the best validation accuracy. Ties do not reset patience. The runner validates
at the deadline if it falls between scheduled checks. It stops if the score has not strictly improved and the
launcher proceeds to the next method. The profile and comparison phases default to fixed budgets.
Pass `--patience-epochs N` to choose a different limit or enable patience for another phase. Use
`--disable-early-stopping` for a full-length replay.

## Run and aggregate

Install the existing dependencies with Python 3.12 and Poetry. City-Networks uses full-graph PyG operators and
the existing dataset loader. The default dependency set is sufficient for this benchmark.

```bash
poetry install --with dev
source ./configure.sh
poetry run python -m quark_attention.benchmarks.gnn.run_scripts.run_city_networks_exp \
  --phase smoke --config city_networks_quark --num-epochs 2
bash experiments/reproduce.sh city-networks-paris --dry-run
bash experiments/reproduce.sh city-networks-paris --method quark
```

The two launcher commands describe and run a short preliminary budget by default. To measure full-context
feasibility, run the following five-update suite. Set a distinct `RUN_SET_NAME` per invocation. The launcher
preserves each method log and continues with the next method on failure.

```bash
RUN_SET_NAME=paris-profile bash experiments/reproduce.sh city-networks-paris \
  --phase profile --num-epochs 5 --validate-every-epochs 1
RUN_SET_NAME=paris-pilot bash experiments/reproduce.sh city-networks-paris \
  --phase preliminary --num-epochs 32 --validate-every-epochs 5
```

Preliminary runs write training loss, accuracy, learning rate and validation curves directly to TensorBoard
using the benchmark event writer. Point TensorBoard at the preliminary run-set directory to see each method’s
curves. Use the epoch view for `train/epoch/loss` and `validate/epoch/acc`.

A separate diagnostic run uses the same QuARK and LSH TensorBoard summaries as the published benchmarks.
For QuARK this includes bucket ID and hard-bit histograms, sampled routing and teacher metrics, residual gates
and controller state. Set a positive `--tensorboard-log-steps` to control how often these events are recorded.
Interpret timings from diagnostic runs separately from ordinary runs.

```bash
poetry run python -m quark_attention.benchmarks.gnn.run_scripts.run_city_networks_exp \
  --phase diagnostics --city paris --config city_networks_quark --num-epochs 12 \
  --tensorboard-log-steps 10 --validate-every-epochs 6 --disable-early-stopping
```

Once a common protocol has been selected, set `CITY_EPOCHS` and `CITY_VALIDATION_EPOCHS` to the approved
training budget and validation cadence. The run directory includes the city, phase and a run-set name.

```bash
RUN_SET_NAME=paris-comparison bash experiments/reproduce.sh city-networks-paris \
  --phase comparison --num-epochs "$CITY_EPOCHS" --validate-every-epochs "$CITY_VALIDATION_EPOCHS"
poetry run python experiments/summarize_results.py city-networks-paris \
  "$QUA_OUT_DIR/experiments/city-networks/paris/comparison/paris-comparison"
```

The summary requires the three prescribed seeds and ordinary comparison records with matching splits, context
and protocol. It preserves seed-level scores and reports median, minimum and maximum accuracy, median training
and validation time, and maximum allocated memory. Training time is synchronized on CUDA and excludes validation
and checkpoint writes. The runner saves per-epoch metrics and timings in `history.jsonl`, a validation-selected
checkpoint, an effective configuration, and a `run_result.json`. CUDA OOM failures produce `failure.json`.

## Random-walk feature pilot

The opt-in `--random-walk-pe` flag appends exact return probabilities for walk lengths 1 through 16 to the
37 released node features. It uses the same PyG transform as MalNetTiny, computed from the full unweighted
road graph without labels, and caches the result under `datasets/derived/city-networks/1.0/random-walk-pe`.
The common architecture, supervision, and full context are unchanged. The run metadata records the input
feature count and walk length.

```bash
RUN_SET_NAME=paris-walk16-quark bash experiments/reproduce.sh city-networks-paris \
  --phase diagnostics --method quark --random-walk-pe --num-epochs 500 \
  --validate-every-epochs 25 --tensorboard-log-steps 25 --disable-early-stopping \
  --quark-routing-loss-weight 0.05
```

For a matched control, omit `--random-walk-pe` and select a different `RUN_SET_NAME`. For the Linear
Transformer, use `--method linear_transformer` and omit `--quark-routing-loss-weight`.

Add `--no-gcn` and use a separate run-set name to test whether the same random-walk features can replace
graph convolution. The input projection feeds GELU directly, with the shared weights initialized identically
for a given seed. The GCN stays enabled by default.

## Paris GraphGPS attention ablation

The tracked runner provides a GraphGPS backbone with parallel GCN and global-attention branches. Each branch
has a residual connection and batch normalization. Their outputs are added before a residual two-layer ReLU
feed-forward block and a final batch normalization. The attention swap keeps the same seeded GCN, feed-forward,
normalization, classification, and attention output-projection parameters. The six methods use the same
attention implementations as the published QuARK benchmarks.
[GraphGPS paper](https://arxiv.org/abs/2205.12454), [City-Networks benchmark](https://github.com/LeonResearch/City-Networks)

With `--backbone graphgps`, the defaults follow the released Paris YAML. The model uses 16 layers, width 32,
one head, branch dropout 0.2, and the 37 released augmented features. AdamW uses a constant learning rate of
0.0005, weight decay of 0.00001, and FP32. Each full-graph pass gives one optimizer step. The default budget is
20,000 steps, with validation at step 1, every 100 steps, and at the requested final step. Set `--patience`
to count validation checks without a strict accuracy improvement. Use `--evaluate-test` to score the held-out
test split once after restoring the validation-selected checkpoint.

Run a short synthetic check with the same TensorBoard writer used for the other benchmarks.

```bash
poetry run python -m quark_attention.benchmarks.gnn.run_scripts.run_city_networks_exp \
  --backbone graphgps --phase smoke --config city_networks_quark \
  --num-epochs 2 --tensorboard-log-steps 1 --unique-postfix graphgps-smoke
```

To reproduce the attached shared-router pilot settings, use width 128 and seed 0. The QuARK objective
has coefficient 0.00213333312 and uses fixed uniformity weight $\lambda_{\mathrm{U}}=2.0$, ten routing bits
per head, and global chunk summaries. Optional CPU offloading of tensors saved for backward is included
below to match the pilot. GPU peak allocation alone omits the offloaded host memory.

```bash
poetry run python -m quark_attention.benchmarks.gnn.run_scripts.run_city_networks_exp \
  --backbone graphgps --city paris --phase diagnostics --config city_networks_quark \
  --graphgps-width 128 --seed 0 --num-epochs 10000 --patience 25 \
  --quark-num-bits 10 --quark-fixed-uniformity-weight 2.0 --quark-routing-loss-weight 0.00213333312 \
  --offload-saved-tensors --tensorboard-log-steps 100 --evaluate-test --unique-postfix shared-10bit
```

Use `--config city_networks_lsh --lsh-bucket-factors 32 32` for a 1,024-bucket LSH comparison.
Omit the QuARK overrides when switching methods. For timing comparisons, use
the same offload policy and disable step diagnostics across methods. Epoch-level TensorBoard training and
validation metrics are still logged. Standard run outputs include the effective configuration, split masks,
history, validation-selected checkpoint, and run result. The GraphGPS runner loads City-Networks through PyG
and requires no checkout of the authors' repository.

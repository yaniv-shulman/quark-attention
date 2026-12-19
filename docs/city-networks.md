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

Each update or validation pass sees the complete graph in release node order. The default GraphGPS backbone
follows the released City-Networks Paris architecture, with 16 layers, one head, branch dropout 0.2, and the
37 released augmented features. This comparison uses width 128 and feed-forward width 256, as in our Paris
pilots. Each layer adds the outputs of parallel GCN and global-attention branches, each with a residual
connection and batch normalization.
A residual two-layer ReLU feed-forward block and batch normalization follow. The six methods share the local
GCN, feed-forward, normalization, readout, and attention output-projection initialization.
[GraphGPS paper](https://arxiv.org/abs/2205.12454), [City-Networks benchmark](https://github.com/LeonResearch/City-Networks)

The node head emits ten logits for each node. QuARK and LSH pad internally to 64-token chunks. For Paris the
full graph has 114,127 nodes, and those methods use 114,176 token slots including padding.

Only training labels enter cross-entropy. QuARK's routing teacher uses unlabeled context from the full graph.
Validation selects the best accuracy checkpoint. The City-Networks launcher evaluates the test split once
after restoring that checkpoint for ordinary GraphGPS runs. With the Python runner, pass `--evaluate-test`
for preliminary or diagnostic runs. Profiling uses training and validation metrics.

| Method | Initial settings |
| --- | --- |
| QuARK | Shared routing, global chunk summaries, 10 bits, 64-token chunks with one neighbor each side |
| LSH / Reformer | One hash round, factorized 64 by 64 buckets, same chunk geometry |
| Performer | 266 positive random features per head, matching the published QuARK benchmarks |
| Linear Transformer | Deterministic ELU+1 features |
| Efficient Attention | Softmax-normalized factorized attention |
| ISAB | 32 inducing points |

QuARK uses the settings of the archived seed-0 pilot with the highest validation accuracy: a shared 10-bit
router, attached gradients, global chunk summaries, fixed uniformity weight $\lambda_{\mathrm{U}}=2.0$, and
overall routing-loss coefficient 0.00213333312. The controller is disabled. The auxiliary sample target is
1,024, the collision temperature is 0.25, router dropout is 0.1, and the initial summary gate is 0.1.
To run a controller ablation explicitly,
pass `--quark-auto-uniformity` with the desired target and update interval. The shell launcher applies any
`--quark-routing-loss-weight` override only to QuARK.

GraphGPS uses FP32 AdamW with a base learning rate of 0.0005, weight decay of 0.00001, and no gradient clipping.
Each epoch processes one full graph and performs one optimizer update. Validation runs at step 1, every
100 updates, and at the final update. Preliminary and diagnostic runs start at the base learning rate by default.
Add `--warmup-steps 100` to use the final comparison's linear ramp to the base rate. The count stays at 100
with a shorter budget of at least 100 updates. Use `--warmup-steps-fraction` to scale warmup with the budget.
Use `--patience` in these runs to stop after a specified number of validation checks without a strict
accuracy improvement. To use the released Paris YAML's 20,000-update budget for a pilot, set `--num-epochs 20000`.
GraphGPS on CUDA offloads tensors saved for backward to CPU by default, as in the pilots. GPU peak allocation
omits that host memory. Use the same placement policy for all methods in a timing comparison.

### Planned Paris attention sensitivity checks

Keep the full graph, split, GraphGPS architecture, optimizer, and training budget fixed. Compare one
attention setting at a time on seed 0. Use validation accuracy and training time to decide whether to
carry a setting into the three-seed comparison.

| Method | Setting | Planned check |
| --- | --- | --- |
| LSH / Reformer | Hash rounds | Compare 1 and 2 at 4,096 buckets. Try 3 or 4 if 2 improves validation enough. |
| ISAB | Number of learned inducing points | Compare 32 and 64 after profiling both settings. |

Keep the chunk neighborhood fixed and use the same number of hashes during training and evaluation.
The one-hash path uses SDPA and supports routing diagnostics. Multiple hashes use the manual attention path.
Profile each setting on the full graph with the final comparison's saved-tensor placement before tuning.

```bash
source ./configure.sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
runner=(poetry run python -m quark_attention.benchmarks.gnn.run_scripts.run_city_networks_exp)
profile_dir="$QUA_OUT_DIR/experiments/city-networks/paris/profile/attention-$(date -u +%Y%m%dT%H%M%SZ)"
profile=(--city paris --backbone graphgps --phase profile --device cuda --seed 0
  --num-epochs 5 --validate-every-epochs 2 --disable-early-stopping --offload-saved-tensors
  --disable-tensorboard --disable-tqdm --experiments-dir "$profile_dir")
for hashes in 1 2; do
  /usr/bin/time -f 'Peak host RSS (KiB) %M' "${runner[@]}" "${profile[@]}" \
    --config city_networks_lsh --lsh-bucket-factors 64 64 --lsh-num-hashes "$hashes" \
    --unique-postfix "hashes-$hashes"
done
for points in 32 64; do
  /usr/bin/time -f 'Peak host RSS (KiB) %M' "${runner[@]}" "${profile[@]}" \
    --config city_networks_isab --isab-num-inducing-points "$points" --unique-postfix "points-$points"
done
```

The tuning commands use the archived QuARK pilot's 10,000-step cap and patience of 25 validation checks.
They use the final warmup, CPU offload, epoch-level TensorBoard logging, and test evaluation at the
validation-selected checkpoint. Omit `--warmup-steps 100` to use the archived pilot's constant learning rate.

```bash
source ./configure.sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
runner=(poetry run python -m quark_attention.benchmarks.gnn.run_scripts.run_city_networks_exp)
tuning_dir="$QUA_OUT_DIR/experiments/city-networks/paris/preliminary/tuning-$(date -u +%Y%m%dT%H%M%SZ)"
tune=(--city paris --backbone graphgps --phase preliminary --device cuda --seed 0
  --num-epochs 10000 --validate-every-epochs 100 --patience 25 --warmup-steps 100
  --offload-saved-tensors --tensorboard-log-steps 0 --evaluate-test --experiments-dir "$tuning_dir")
for points in 32 64; do
  "${runner[@]}" "${tune[@]}" --config city_networks_isab \
    --isab-num-inducing-points "$points" --unique-postfix "points-$points"
done
for hashes in 1 2; do
  "${runner[@]}" "${tune[@]}" --config city_networks_lsh \
    --lsh-bucket-factors 64 64 --lsh-num-hashes "$hashes" --unique-postfix "hashes-$hashes"
done
```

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
bash experiments/reproduce.sh city-networks-paris --method performer
```

The launcher commands describe and run the 10,000-update default protocol. To measure full-context
feasibility, run the following five-update suite. Set a distinct `RUN_SET_NAME` per invocation. The launcher
preserves each method log and continues with the next method on failure.

```bash
RUN_SET_NAME=paris-profile bash experiments/reproduce.sh city-networks-paris \
  --phase profile --num-epochs 5 --validate-every-epochs 1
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

The final GraphGPS comparison uses the same protocol for all six attention methods on seeds 52, 53, and 54.
Each run uses exactly 10,000 optimizer steps with early stopping disabled. The learning rate rises linearly
to 0.0005 over the first 100 steps and stays at 0.0005 for the rest of the run. The best validation
checkpoint is used for test evaluation. The run directory includes the city, phase, and run-set name.
Run `bash experiments/reproduce.sh city-networks-paris --phase comparison` for the default attention settings.
To aggregate after tuning, set `lsh_hashes` and `isab_points` to the selected values and use one run-set
directory for all methods.

```bash
source ./configure.sh
lsh_hashes=1
isab_points=32
run_set="$QUA_OUT_DIR/experiments/city-networks/paris/comparison/paris-$(date -u +%Y%m%dT%H%M%SZ)"
for method in quark lsh performer linear_transformer efficient_attention isab; do
  options=()
  case "$method" in
    lsh) options=(--lsh-bucket-factors 64 64 --lsh-num-hashes "$lsh_hashes") ;;
    isab) options=(--isab-num-inducing-points "$isab_points") ;;
  esac
  poetry run python -m quark_attention.benchmarks.gnn.run_scripts.run_city_networks_exp \
    --city paris --config "city_networks_$method" --phase comparison --seed 52 --num-experiments 3 \
    --experiments-dir "$run_set" --unique-postfix "$method" "${options[@]}"
done
poetry run python experiments/summarize_results.py city-networks-paris "$run_set"
```

The summary requires the three prescribed seeds, matching shared protocols, and matching per-run model settings
and parameter counts within each method. It reports different Git revisions for review when the settings agree.
It preserves seed-level scores and reports median, minimum and maximum accuracy, median training
and validation time, and maximum allocated memory. Training time is synchronized on CUDA and excludes validation
and checkpoint writes. The runner saves per-epoch metrics and timings in `history.jsonl`, a validation-selected
checkpoint, an effective configuration, and a `run_result.json`. CUDA OOM failures produce `failure.json`.
Choose a new `--unique-postfix` or run-set directory for repeats to preserve existing artifacts.

## Earlier Products-style feature pilot

Use `--backbone products` to replay the earlier two-layer reversible Transformer with its single input GCN,
cosine schedule, warmup, and gradient clipping. The opt-in `--random-walk-pe` flag appends exact return
probabilities for walk lengths 1 through 16 to the
37 released node features. It uses the same PyG transform as MalNetTiny, computed from the full unweighted
road graph without labels, and caches the result under `datasets/derived/city-networks/1.0/random-walk-pe`.
The common architecture, supervision, and full context are unchanged. The run metadata records the input
feature count and walk length.

```bash
RUN_SET_NAME=paris-walk16-quark bash experiments/reproduce.sh city-networks-paris \
  --backbone products --phase diagnostics --method quark --random-walk-pe --num-epochs 500 \
  --validate-every-epochs 25 --tensorboard-log-steps 25 --disable-early-stopping \
  --quark-routing-loss-weight 0.05
```

For a matched control, omit `--random-walk-pe` and select a different `RUN_SET_NAME`. For the Linear
Transformer, use `--method linear_transformer` and omit `--quark-routing-loss-weight`.

Add `--no-gcn` and use a separate run-set name to test whether the same random-walk features can replace
graph convolution. The input projection feeds GELU directly, with the shared weights initialized identically
for a given seed. The GCN stays enabled by default.

## Archived fixed-weight QuARK pilot settings

The archived seed-0 run used patience of 25 validation checks and TensorBoard routing diagnostics every
100 optimizer steps. The command below uses the same training and routing settings. The GraphGPS model
now constructs its own layers directly. Fresh runs use a different parameter initialization from the
archived adapter at the same seed. Omit `--patience 25` for the fixed 10,000-update budget.

```bash
poetry run python -m quark_attention.benchmarks.gnn.run_scripts.run_city_networks_exp \
  --city paris --phase diagnostics --config city_networks_quark \
  --patience 25 --evaluate-test --unique-postfix shared-10bit-fixed-2.0
```

Use `--quark-fixed-uniformity-weight 1.5` and a distinct output postfix to use the earlier pilot's weight.

Use `--config city_networks_lsh --lsh-bucket-factors 32 32` for a 1,024-bucket LSH comparison.
For timing comparisons, use the same offload policy and disable step diagnostics across methods.
Epoch-level TensorBoard training and
validation metrics are still logged. Standard run outputs include the effective configuration, split masks,
history, validation-selected checkpoint, and run result. The GraphGPS runner loads City-Networks through PyG
and requires no checkout of the authors' repository.

# Reproducing the QuARK Attention experiments

## Datasets

Set `QUA_DATA_DIR` to a writable directory with sufficient space. The examples
use the default `data/` directory. If the base directory is already named
`datasets`, the loaders use it directly.

- **MalNetTiny** uses `data/datasets/derived/malnet-tiny/1.0/`. PyTorch
  Geometric downloads the official splits, and the runner caches the
  features after compacting graph node IDs.
- **OGBN-Products** uses `data/datasets/raw/ogbn-products/1.0/`. OGB
  downloads and processes the node data on first use.
- **OpenABC-D** uses `data/datasets/raw/openabc-d-ml-ready/1.0/`. Extract
  the outer archive here and leave the per-design graph archives intact.
- **City-Networks Paris** uses `data/datasets/raw/city-networks/1.0/augmented/`. PyTorch Geometric 2.7.0
  downloads the augmented graph and released train, validation, and test masks on first use. Road data
  © OpenStreetMap contributors. [Dataset paper][city-networks], [PyG loader][city-loader],
  [OpenStreetMap attribution and license][osm].

Use the dataset providers' releases. [MalNetTiny in PyTorch Geometric][malnet],
[OGBN-Products in Open Graph Benchmark][products], and [OpenABC-D on Zenodo][abc].

OpenABC-D uses the 18.6 GB `OPENABC2_DATASET.zip`. Allow room for its extracted
contents and a preprocessing cache. Use the publisher's checksum to verify
the downloaded archive and place its contents under the configured dataset
root.

```bash
source ./configure.sh
data_root="$QUA_DATA_DIR/datasets"
if [[ "${QUA_DATA_DIR##*/}" == datasets ]]; then
  data_root="$QUA_DATA_DIR"
fi
abc_dir="$data_root/raw/openabc-d-ml-ready/1.0"
mkdir -p "$abc_dir"
unzip /path/to/OPENABC2_DATASET.zip -d "$abc_dir"
```

The loader expects `OPENABC2_DATASET/synthesisStatistics.pickle` and
`OPENABC2_DATASET/processed/`. Use the official PyG CUDA 12.8 wheel installed
by the `products` group for the reported Products sampler. [PyG wheel index][pyg].

## Comparison runs

```bash
bash experiments/reproduce.sh malnet-tiny
bash experiments/reproduce.sh openabc-d
bash experiments/reproduce.sh products
```

Each command trains QuARK, LSH/Reformer, Performer, Linear Transformer,
Efficient Attention, and ISAB with seeds 52, 53, and 54. These are full
training jobs. Products runs can take many hours per seed.

- **MalNetTiny** trains for 100 epochs with validation once per epoch and
  early stopping disabled. The paper reports training seconds per epoch.
- **OpenABC-D** trains for up to five epochs, with validation every 2,000
  optimizer steps and a patience of six validation checks after epoch 2.
  The paper reports training seconds per 100 optimizer steps.
- **OGBN-Products** trains for 13 epochs with validation once per epoch and
  early stopping disabled. The paper reports training seconds per epoch.

OpenABC-D also validates at epoch boundaries when enough steps have elapsed
since the previous check. Its QuARK seed 52 uses step diagnostics. The
paper includes that seed in task metrics. Timing uses the two runs with
diagnostics disabled.

Use `--dry-run` to print commands without creating a run directory.
Use `--method` with a comparison suite to rerun a single method.
`RUN_SET_NAME` sets a name under `$QUA_OUT_DIR/experiments/`.
Each launcher invocation requires a fresh run directory. Keep partial
runs and targeted reruns in their own directories to preserve existing results.

### City-Networks Paris

The Paris comparison uses the full 114,127-node graph and follows the released GraphGPS architecture
with 16 layers, width 128, and residual dropout 0.2. All six methods run seeds 52, 53, and 54 for
7,000 updates using AdamW with learning rate 0.0005, weight decay 0.00001, and 100 linear warmup updates.
Validation runs at update 1 and every 100 updates, with early stopping disabled. QuARK uses a 12-bit
router, fixed uniformity weight 2.25, and routing-loss weight 0.00213333312. LSH uses one hash round
and 4,096 buckets, Performer uses 266 random features, and ISAB uses 64 inducing points.
Run on CUDA with sufficient host RAM for saved-tensor offload.

Preview the six commands with `bash experiments/reproduce.sh city-networks-paris --phase comparison --dry-run`.
To reproduce the comparison and record each method's peak host RSS, run the following.

```bash
(
  set -e
  source ./configure.sh
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  parent="$QUA_OUT_DIR/experiments/city-networks/paris/comparison"
  mkdir -p -- "$parent"
  run_set="$(mktemp -d "$parent/paris-XXXXXX")"
  failed=0
  for method in quark lsh performer linear_transformer efficient_attention isab; do
    if ! poetry run /usr/bin/time -f '%M' -o "$run_set/$method.rss-kib" \
      python -m quark_attention.benchmarks.gnn.run_scripts.run_city_networks_exp \
      --config "city_networks.city_networks_$method" --city paris \
      --phase comparison --device cuda --disable-tqdm \
      --tensorboard-log-steps 0 --experiments-dir "$run_set" --unique-postfix "$method"; then
      failed=1
    fi
  done
  if ((failed != 0)); then
    exit 1
  fi
  poetry run python experiments/summarize_results.py city-networks-paris "$run_set" \
    --output "$run_set/summary.json"
)
```

The summary reports per-seed accuracy at the validation-selected checkpoint, task-score ranges and medians,
and peak GPU allocation. Training time averages all updates within each seed and reports the median across
seeds. Divide the peak host RSS in each `*.rss-kib` file by 1,048,576 to report GiB alongside the GPU peak.

To retry a missing Paris seed, use the same method command and `--experiments-dir`, with `--seed 54 --num-experiments 1`
for seed 54. Choose a fresh `--unique-postfix` ending in an underscore followed by the method name, such as
`retry_54_quark` for QuARK, and a separate RSS filename. Run the same summary command when every method has one
completed result for each of seeds 52–54. It collects the results directly from the original and retry directories.

## Ablations and diagnostic runs

```bash
bash experiments/reproduce.sh malnet-ablations
bash experiments/reproduce.sh malnet-router-sharing
bash experiments/reproduce.sh malnet-diagnostics
bash experiments/reproduce.sh products-diagnostics
```

- **MalNetTiny ablations** run sorted chunks, projected bucket summaries,
  learned routing with detached samples, and frozen routing with detached
  samples on seeds 52–54. The learned, attached comparison comes from the
  main MalNetTiny QuARK runs.
- **MalNetTiny router sharing ablation** runs the four variants in the
  manuscript's *Routing Encoder Sharing Ablation* appendix. It uses seeds 52–54,
  100 epochs, the main MalNetTiny splits and validation checkpoint selection,
  and disables early stopping and TensorBoard. The default shared router is
  the same configuration as the main MalNetTiny QuARK run. The width choices
  pair the variants at roughly 3.30M and 4.30M parameters.
- **MalNetTiny diagnostics** use seed 52 with TensorBoard measurements every
  20 optimizer steps. They include targets 0.02, 0.05, 0.10, and 0.25, the LSH
  baseline, and both detached-sample controls. The target-0.05 run also
  supplies the learned, attached series in the router ablation figure.
- **Products diagnostics** use seed 52 for 10 epochs and measure every 1,000
  optimizer steps. The targets are 0.015, 0.025, 0.0375, 0.05, 0.10, and 0.20.
  The maximum uniformity weight is 10 for targets 0.05 and 0.10 and 100 for
  the other targets. LSH runs with the same diagnostic cadence.

The manuscript appendix describes the exact model, batch, and split settings.
The Python configuration modules live in `src/quark_attention/benchmarks/gnn/configs/`.

### MalNetTiny configuration map

The [MalNetTiny configs](../src/quark_attention/benchmarks/gnn/configs/malnet_tiny)
share `_malnet_tiny_base.py`, which sets the data, model, and training protocol
from Appendix A.3. To select a config directly, append a suffix from the
table to `malnet_tiny.malnet_tiny_` and pass it to the runner's `--config`.

| Suffix | Variant | Paper |
| --- | --- | --- |
| `quark` | Learned routing, attached samples, and global chunk summaries | Tables 3, 9, B.13 |
| `lsh` | Reformer with one hash round and 128 buckets | Tables 3, 8 and Figure 4 |
| `performer` | Performer with 266 positive random features per head | Table 3 |
| `linear_transformer` | Deterministic linear attention with the ELU+1 feature map | Table 3 |
| `efficient_attention` | Factorized attention with softmax normalization | Table 3 |
| `isab` | Induced set attention with 64 inducing points | Table 3 |
| `quark_sorted_chunk` | Learned routing with sorted chunks | Table B.13 |
| `quark_bucket_summary_projected` | Learned routing with projected bucket summaries | Table B.13 |
| `quark_detached_samples` | Learned router trained on detached samples | Tables 9–10 and Figure 5 |
| `quark_frozen_router` | Randomly initialized router held fixed, with detached samples | Tables 9–10 and Figure 5 |
| `quark_layerwise_param_matched` | Eight independent 32-unit routers | Routing Encoder Sharing Ablation |
| `quark_shared_wide` | One shared 2,048-unit router | Routing Encoder Sharing Ablation |
| `quark_layerwise` | Eight independent 256-unit routers | Routing Encoder Sharing Ablation |

`malnet-diagnostics` reuses `quark` for the four controller targets in
Table 8 and Figure 4 via `--quark-target-utilization`. The target-0.05 run supplies the learned,
attached diagnostic in Table 10 and Figure 5. The `malnet-tiny` suite supplies
the learned, attached performance row in Table 9 and the chunk-summary row
in Table B.13.

## Regression checks

Start with `make check`. The benchmark tests import the paper configs,
exercise attention variants on small batches, and check the launcher arguments.
For end-to-end changes, run one seed through each affected benchmark and verify
that training, validation, test evaluation, and result writing complete.
A cached MalNetTiny run can use one epoch. Products can cap training and
evaluation with `--max-train-batches 1 --max-eval-batches 1`. OpenABC-D's
synthetic ML-ready fixture can exercise the loader and runner without
preprocessing the full archive. Use full paper settings when comparing reported
accuracy or timing.

## Tables and figures

Each run writes a checkpoint, metrics in `run_result.json`, and a log.
The runners also write per-method aggregates and copy the selected Python
configuration. The launcher prints and logs each selected variant.

Pass the directory of a completed suite to the analysis scripts. The examples
use names chosen with `RUN_SET_NAME`.

```bash
poetry run python experiments/summarize_results.py malnet-tiny "$QUA_OUT_DIR/experiments/malnet"
poetry run python experiments/summarize_results.py openabc-d "$QUA_OUT_DIR/experiments/openabc"
poetry run python experiments/summarize_results.py products "$QUA_OUT_DIR/experiments/products"
poetry run python experiments/summarize_results.py malnet-ablations "$QUA_OUT_DIR/experiments/malnet-variants"
poetry run python experiments/summarize_results.py malnet-router-sharing "$QUA_OUT_DIR/experiments/router-sharing"
```

The JSON reports task-score medians, minima, maxima, and individual seed
scores. It also reports median runtimes and peak allocated GiB. For the
dataset table, use the split context statistics from the MalNetTiny and
OpenABC-D run outputs. Profile the Products context lengths separately using
the cached Products data and an effective configuration from a main run.

```bash
poetry run python experiments/profile_products_contexts.py \
  --effective-config /path/to/products/run_01/effective_config.json
```

Generate figures and diagnostic table values from the event logs.
The table scripts average the last 50 complete steps for MalNetTiny and
the last ten for Products, across eight layers per step. The plots
smooth the step series for display and preserve the original data in JSON.

```bash
poetry run python paper/scripts/plot_routing_diagnostics.py \
  malnet-sweep "$QUA_OUT_DIR/experiments/malnet-diag"
poetry run python paper/scripts/plot_routing_diagnostics.py \
  malnet-router "$QUA_OUT_DIR/experiments/malnet-diag"
poetry run python paper/scripts/plot_routing_diagnostics.py \
  products-sweep "$QUA_OUT_DIR/experiments/products-diag"
```

The cross-benchmark scorecard reads the four main performance tables in the manuscript. Task quality includes Paris.
Training and memory efficiency cover MalNetTiny, OpenABC-D, and OGBN-Products, which use the same device-memory policy.
The generator writes its output under `$QUA_OUT_DIR/paper/graphics`.
Use `--check` to validate the copy shipped with the paper.

```bash
poetry run python paper/scripts/plot_cross_benchmark_scores.py
poetry run python paper/scripts/plot_cross_benchmark_scores.py --check
```

The task-metric range figure and exact appendix endpoints use the observed minima, medians, and maxima in
[the range CSV](../paper/graphics/task_metric_ranges.csv). The generator writes both files under
`$QUA_OUT_DIR/paper/graphics`. Use `--check` to verify the manuscript medians, appendix endpoints,
and figure data hash.

```bash
poetry run python paper/scripts/plot_task_metric_ranges.py
poetry run python paper/scripts/plot_task_metric_ranges.py --check
```

[abc]: https://zenodo.org/records/6399454
[malnet]: https://pytorch-geometric.readthedocs.io/en/2.7.0/generated/torch_geometric.datasets.MalNetTiny.html
[products]: https://ogb.stanford.edu/docs/nodeprop/#ogbn-products
[pyg]: https://data.pyg.org/whl/torch-2.9.0%2Bcu128.html
[city-networks]: https://arxiv.org/abs/2503.09008
[city-loader]: https://pytorch-geometric.readthedocs.io/en/2.7.0/generated/torch_geometric.datasets.CityNetwork.html
[osm]: https://www.openstreetmap.org/copyright

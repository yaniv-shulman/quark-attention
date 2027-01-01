# QuARK Attention: Learning Quantized K-Way Routing for Sparse Transformers

[![License: MIT][mit-badge]](#license)
[![Python 3.12][python-badge]](pyproject.toml)
[![Lint and tests on main][checks-badge]][checks-workflow]

**Yaniv Shulman** · January 1, 2027 · [Zenodo preprint](https://doi.org/10.5281/zenodo.25859063)

[Paper source](paper/quark_attention.tex) · [Reproduction guide](docs/reproduction.md) · [Citation](#citation)

Self-attention flexibly models interactions between tokens at a computational cost that grows quadratically with
sequence length. QuARK Attention formulates content-adaptive sparse routing as learning a discrete partition of the
model's attention graph, where attention weights describe relationships between tokens. A differentiable auxiliary
objective trains the routing encoder jointly with the Transformer and shapes the representations that determine
attention. This lets the routing structure and attention patterns adapt together during task training.

Sigmoid-relaxed binary addresses let the model estimate the probability that two tokens land in the same bucket.
Alignment encourages pairs with high attention weights to share an address. Log-uniformity discourages excess
background collisions. The forward pass uses hard bucket-sorted sparse attention, and the auxiliary objective
supplies the gradients that train the router.

Across four controlled graph benchmarks, QuARK improves median test accuracy on MalNetTiny by 5.0 percentage points
over the strongest baseline and achieves the lowest aggregate normalized test error on OpenABC-D. On City-Networks
Paris, QuARK improves median test accuracy by 1.28 percentage points over LSH. The routing diagnostics show that
stronger collision enrichment, broader bucket use, and greater preservation of high-attention pairs are each incomplete
predictors of task performance. These findings support learning sparse attention by focusing on the token relationships
that matter to the downstream task.

This repository provides the PyTorch implementation, experiment and analysis scripts, and the manuscript source.

## How QuARK works

- **Assign a binary address.** A small routing network is shared across Transformer layers. It uses each layer's
  query vectors to produce an address for each token and attention head.
- **Learn from sampled comparisons.** During training, the model scores a sample of query–key pairs and uses those
  scores to teach the router. Soft probabilities for each bit let the router estimate how likely two addresses are
  to match. The training objective encourages important pairs to share an address and discourages excess matches
  in the background. Gradients from this objective reach both the router and the Transformer.
- **Run attention on nearby chunks.** The forward pass uses hard binary addresses to sort tokens within each head,
  then computes attention over nearby chunks in that sorted order. The main variant also lets distant chunks
  exchange information through pooled summaries.

<!-- pyml disable-next-line no-inline-html -->
<a href="paper/graphics/quark_arch.png">
  <img src="paper/graphics/quark_arch.png" width="635" alt="QuARK routing, sparse execution, and training paths">
</a>

*Dashed arrows mark discrete or stop-gradient paths. Dotted red arrows show gradient flow. Select either figure
for a full-size view.*

## Results

The study trains the models from scratch and compares QuARK with five sparse or approximate attention baselines.
The paper reports median test scores across three seeds. OpenABC-D's normalized mean absolute error (MAE) averages the
errors for predicting node count and delay after scaling each by its training-set standard deviation.

<!-- pyml disable-next-line no-inline-html -->
<a href="paper/graphics/cross_benchmark_scores.png">
  <img src="paper/graphics/cross_benchmark_scores.png" width="690"
       alt="Task quality, memory efficiency, and training-time efficiency across six methods">
</a>

*The scorecard compares task quality, training time, and peak memory as separate measures. The paper normalizes
each measure within each dataset. Task quality averages across four benchmarks. Training and memory efficiency
average across MalNetTiny, OpenABC-D, and OGBN-Products. Higher is better on every axis.*

## Reproduce the experiments

Use Python 3.12 and Poetry 2.

```bash
poetry install
source ./configure.sh
bash experiments/reproduce.sh malnet-tiny --dry-run
```

The dry run prints the paper commands without starting training. To run the main comparisons, use the same launcher
with the suite names below. OpenABC-D requires the ML-ready dataset archive, and the reported Products sampler uses
the optional `products` dependency group (`poetry install --with products`) on Linux x86-64 with CUDA 12.8.

```bash
bash experiments/reproduce.sh malnet-tiny
bash experiments/reproduce.sh openabc-d
bash experiments/reproduce.sh products
```

For the full-graph comparison, see the [City-Networks Paris instructions](docs/reproduction.md#city-networks-paris).

The main comparisons run full training jobs. The launcher also provides `malnet-ablations`, `malnet-router-sharing`,
`malnet-diagnostics`, and `products-diagnostics`. The reproduction guide covers dataset setup, single-method reruns,
the mapping from configs to the paper, and regeneration of tables and figures. [Reproduction guide](docs/reproduction.md)

The default dataset cache and output directories are `data/` and `out/`. Set `QUA_DATA_DIR` or `QUA_OUT_DIR`
before sourcing `configure.sh` to override them.

## Repository layout

- Attention implementations and routing objectives. [Transformer code](src/quark_attention/models/transformer)
- Dataset loaders, model wrappers, and experiment configs. [Graph benchmarks](src/quark_attention/benchmarks/gnn)
- Reproduction launcher, results summarizer, and Products context profiler. [Experiment scripts](experiments)
- Manuscript source, bibliography, figures, and plotting tools. [Paper directory](paper)

## Build the paper

Install TeX Live with `latexmk`, BibTeX, and the LaTeX extra and science packages. TeX lint uses ChkTeX.

```bash
make paper
make lint-tex
```

The build writes `quark_attention.pdf` and its intermediates to `$QUA_OUT_DIR/paper`.

## Development checks

```bash
poetry install --with dev,products
make check
make coverage
```

`make check` runs Python, Markdown, and shell linting, type checks, and pytest. The test suite includes runner
regressions and small attention tests. GitHub Actions runs the same checks on a Linux CPU runner for pushes
and pull requests to `main` and `public-release`.
Development conventions and pull request guidance are in the [contributing guide](CONTRIBUTING.md).

## Citation

For the implementation and experiment code, use the software citation in [CITATION.cff](CITATION.cff).

For the paper, use the following reference to the [Zenodo preprint](https://doi.org/10.5281/zenodo.25859063).

```bibtex
@misc{shulman_2027_25859063,
  author       = {Shulman, Yaniv},
  title        = {{QuARK Attention}: Learning Quantized {K-Way} Routing
                  for Sparse Transformers},
  month        = jan,
  year         = {2027},
  publisher    = {Zenodo},
  version      = {2},
  doi          = {10.5281/zenodo.25859063},
  url          = {https://doi.org/10.5281/zenodo.25859063},
}
```

## License

- Original QuARK code is available under the [MIT License](LICENSE).
- The Hugging Face Reformer adaptations in [`model.py`][reformer-model] and [`lsh_attention.py`][reformer-lsh]
  retain their upstream notices and are distributed under the [Apache License, Version 2.0](LICENSE.Apache-2.0.txt).
- Elsevier's [`elsarticle.cls`](paper/elsarticle.cls) is distributed under the
  [LaTeX Project Public License, version 1.2 or later][lppl], as stated in the class file.

[mit-badge]: https://img.shields.io/badge/License-MIT-yellow.svg
[python-badge]: https://img.shields.io/badge/Python-3.12-blue.svg
[checks-badge]: https://github.com/yaniv-shulman/quark-attention/actions/workflows/checks.yml/badge.svg?branch=main
[checks-workflow]: https://github.com/yaniv-shulman/quark-attention/actions/workflows/checks.yml
[reformer-model]: src/quark_attention/models/transformer/custom_reformer/model.py
[reformer-lsh]: src/quark_attention/models/transformer/custom_reformer/lsh_attention.py
[lppl]: https://www.latex-project.org/lppl/

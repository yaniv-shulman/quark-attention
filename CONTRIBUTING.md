# Contributing to QuARK Attention

Contributions to the implementation, tests, experiment documentation, and manuscript are welcome. Focus each change
on a specific issue so reviewers can see which behavior or result it affects.

## Development setup

Use Python 3.12 and Poetry 2. On Linux x86-64, install the development tools and the PyTorch Geometric neighbor
sampler used by the Products tests.

```bash
poetry install --with dev,products
source ./configure.sh
make check
```

`make check` runs Ruff, mypy, PyMarkdown, ShellCheck, shfmt, and pytest. The default data and output locations
are `data/` and `out/`. Set `QUA_DATA_DIR` and `QUA_OUT_DIR` before sourcing `configure.sh` to use other paths.

## Code and tests

- Add type hints and Google-style docstrings. Keep Python and Markdown lines within 120 characters.
- Mirror the source package structure under `tests/`. Append `_tests` to each mirrored package directory
  and include an `__init__.py` file.
- Add a focused regression test for behavior changes. Use the `mocker` fixture from pytest-mock for mocks and spies
  and `monkeypatch` for environment variables or other process state.

Run a test package during development with `poetry run pytest --pyargs tests.benchmarks_tests.gnn_tests`.

## Experiments and manuscript

Preserve seed lists, dataset splits, checkpoint selection, and timing boundaries. If a change affects the
experiment protocol or a reported result, update the corresponding code, documentation, and manuscript together.

For runner changes, check the launcher with `--dry-run` and run a short experiment on each affected benchmark.
Use the paper settings when comparing reported accuracy or runtime. See the [reproduction guide](docs/reproduction.md).

Run the build and TeX lint for edits to the manuscript or its assets. [Manuscript source](paper/quark_attention.tex)

```bash
make paper lint-tex
```

If you change the cross-benchmark table or plot, also run
`poetry run python paper/scripts/plot_cross_benchmark_scores.py --check`.

## Issues and pull requests

For a reproducibility issue, include the commit, benchmark or launcher command, config, seed, and the expected
and observed results. Include hardware and software versions when they affect the result, along with a short
log excerpt if it helps explain the failure.

In a pull request, summarize the change, list any affected benchmarks or manuscript sections, and report the
checks you ran. Keep datasets, checkpoints, generated outputs, and local research copies out of Git.

#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd -- "${root}"
# shellcheck source=configure.sh
source "${root}/configure.sh"
cd -- paper

case "${1:-}" in
  build)
    mkdir -p -- "${QUA_OUT_DIR}/paper"
    latexmk -pdf -halt-on-error -interaction=nonstopmode \
      -outdir="${QUA_OUT_DIR}/paper" quark_attention.tex
    ;;
  lint)
    # Keep the release-candidate source's macro spacing, math, and terminology.
    chktex -q -n1 -n3 -n8 -n10 -n12 -n13 -n24 -n31 \
      quark_attention.tex graphics/cross_benchmark_scorecard.tex graphics/task_metric_range_endpoints.tex
    ;;
  *)
    printf 'Usage: bash paper/scripts/paper.sh {build|lint}\n' >&2
    exit 2
    ;;
esac

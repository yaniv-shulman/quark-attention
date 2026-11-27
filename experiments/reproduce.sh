#!/usr/bin/env bash
set -euo pipefail

usage() {
  printf '%s\n' 'Usage: bash experiments/reproduce.sh SUITE [--dry-run] [--method METHOD]' \
    'Suites: malnet-tiny, openabc-d, products, malnet-ablations, malnet-router-sharing,' \
    '        malnet-diagnostics, products-diagnostics' \
    'Comparison methods: quark, lsh, performer, linear_transformer, efficient_attention, isab'
}

suite="${1:-}"
if [[ "${suite}" == --help || "${suite}" == -h ]]; then
  usage
  exit 0
fi
if [[ -z "${suite}" ]]; then
  usage >&2
  exit 2
fi
shift
dry_run=false
method=""
while (($# > 0)); do
  case "$1" in
    --dry-run)
      dry_run=true
      shift
      ;;
    --method)
      method="${2:?Supply a method name.}"
      shift 2
      ;;
    *)
      usage >&2
      exit 2
      ;;
  esac
done

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "${root}"
# shellcheck source=configure.sh
source "${root}/configure.sh"

methods=(quark lsh performer linear_transformer efficient_attention isab)
if [[ -n "${method}" ]]; then
  if [[ ! "${suite}" =~ ^(malnet-tiny|openabc-d|products)$ ||
    ! "${method}" =~ ^(quark|lsh|performer|linear_transformer|efficient_attention|isab)$ ]]; then
    usage >&2
    exit 2
  fi
  methods=("${method}")
fi

case "${suite}" in
  malnet-tiny | malnet-ablations | malnet-router-sharing | malnet-diagnostics)
    dataset=malnet_tiny
    runner=run_malnet_tiny_exp
    epochs=100
    stopping=(--disable-early-stopping)
    ;;
  openabc-d)
    dataset=openabc_d
    runner=run_openabc_d_ml_ready_exp
    epochs=5
    stopping=(--validate-every-steps 2000 --patience 6 --patience-min-epochs 2)
    ;;
  products | products-diagnostics)
    dataset=products
    runner=run_products_exp
    epochs=13
    stopping=(--disable-early-stopping)
    if [[ "${suite}" == products-diagnostics ]]; then
      epochs=10
      stopping=(--patience 7)
    fi
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac

run_set="${RUN_SET_NAME:-${suite}_$(date -u +%Y%m%dT%H%M%SZ)}"
if [[ ! "${run_set}" =~ ^[[:alnum:]][[:alnum:]_.-]*$ ]]; then
  printf 'RUN_SET_NAME must be a single directory name beginning with a letter or digit.\n' >&2
  exit 2
fi
experiments_dir="${QUA_OUT_DIR}/experiments/${run_set}"
if [[ "${dry_run}" == false ]]; then
  mkdir -p -- "${QUA_OUT_DIR}/experiments"
  mkdir -- "${experiments_dir}"
  printf 'Results directory: %s\n' "${experiments_dir}"
fi

run_variant() {
  local variant="$1" label="$2" seed="$3" repeats="$4"
  shift 4
  local -a command=(
    poetry run python -m "quark_attention.benchmarks.gnn.run_scripts.${runner}"
    --config "${dataset}.${dataset}_${variant}"
    --seed "${seed}" --num-experiments "${repeats}" --num-epochs "${epochs}"
    "${stopping[@]}" --disable-tqdm
    --experiments-dir "${experiments_dir}" --unique-postfix "${label}"
    "$@"
  )
  if [[ "${dry_run}" == true ]]; then
    printf '%q ' "${command[@]}"
    printf '\n'
  else
    printf '\nRunning %s\n' "${label}"
    "${command[@]}" 2>&1 | tee "${experiments_dir}/${label}.launcher.log"
  fi
}

case "${suite}" in
  malnet-tiny)
    for variant in "${methods[@]}"; do
      run_variant "${variant}" "${variant}" 52 3 --disable-tensorboard
    done
    ;;
  openabc-d)
    for variant in "${methods[@]}"; do
      if [[ "${variant}" == quark ]]; then
        run_variant quark quark_seed52_diagnostics 52 1
        run_variant quark quark 53 2 --disable-tensorboard
      else
        run_variant "${variant}" "${variant}" 52 3 --disable-tensorboard
      fi
    done
    ;;
  products)
    for variant in "${methods[@]}"; do
      run_variant "${variant}" "${variant}" 52 3 --tensorboard-log-steps 0
    done
    ;;
  malnet-ablations)
    for variant in quark_sorted_chunk quark_bucket_summary_projected quark_detached_samples quark_frozen_router; do
      run_variant "${variant}" "${variant}" 52 3 --disable-tensorboard
    done
    ;;
  malnet-router-sharing)
    for variant in quark quark_layerwise_param_matched quark_shared_wide quark_layerwise; do
      run_variant "${variant}" "${variant}" 52 3 --disable-tensorboard
    done
    ;;
  malnet-diagnostics)
    for target in 0.02 0.05 0.10 0.25; do
      run_variant quark "quark_target_${target/./_}" 52 1 --quark-target-utilization "${target}"
    done
    run_variant lsh lsh 52 1
    run_variant quark_detached_samples quark_detached_samples 52 1
    run_variant quark_frozen_router quark_frozen_router 52 1
    ;;
  products-diagnostics)
    for target in 0.015 0.025 0.0375 0.05 0.10 0.20; do
      max_weight=100
      if [[ "${target}" == 0.05 || "${target}" == 0.10 ]]; then
        max_weight=10
      fi
      run_variant quark "quark_target_${target/./_}" 52 1 \
        --quark-target-utilization "${target}" --quark-uniformity-weight-max "${max_weight}"
    done
    run_variant lsh lsh 52 1
    ;;
esac

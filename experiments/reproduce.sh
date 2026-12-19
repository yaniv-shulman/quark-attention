#!/usr/bin/env bash
set -euo pipefail

usage() {
  printf '%s\n' 'Usage: bash experiments/reproduce.sh SUITE [--dry-run] [--method METHOD]' \
    'Suites: malnet-tiny, openabc-d, products, malnet-ablations, malnet-router-sharing,' \
    '        malnet-diagnostics, products-diagnostics, city-networks-{paris,shanghai,la,london}' \
    'City options: --phase preliminary|profile|diagnostics|comparison, --num-epochs N, --validate-every-epochs N' \
    'City model options: --backbone graphgps|products (default: graphgps), --random-walk-pe, --no-gcn' \
    'City diagnostics option: --tensorboard-log-steps N' \
    'City QuARK option: --quark-routing-loss-weight W' \
    'City stopping options: --patience-epochs N or --disable-early-stopping' \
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
city_phase=""
city_backbone=""
city_epochs=""
city_validation=""
city_log_steps=""
city_patience_epochs=""
city_stop_disabled=false
city_quark_loss_weight=""
city_random_walk_pe=false
city_no_gcn=false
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
    --phase)
      city_phase="${2:?Supply a City-Networks phase.}"
      shift 2
      ;;
    --backbone)
      city_backbone="${2:?Supply a City-Networks backbone.}"
      shift 2
      ;;
    --num-epochs)
      city_epochs="${2:?Supply a City-Networks epoch count.}"
      shift 2
      ;;
    --validate-every-epochs)
      city_validation="${2:?Supply a City-Networks validation cadence.}"
      shift 2
      ;;
    --tensorboard-log-steps)
      city_log_steps="${2:?Supply a City-Networks diagnostic logging cadence.}"
      shift 2
      ;;
    --patience-epochs)
      city_patience_epochs="${2:?Supply a City-Networks patience in epochs.}"
      shift 2
      ;;
    --disable-early-stopping)
      city_stop_disabled=true
      shift
      ;;
    --quark-routing-loss-weight)
      city_quark_loss_weight="${2:?Supply a QuARK routing-loss weight.}"
      shift 2
      ;;
    --random-walk-pe)
      city_random_walk_pe=true
      shift
      ;;
    --no-gcn)
      city_no_gcn=true
      shift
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
  if [[ ! "${suite}" =~ ^(malnet-tiny|openabc-d|products|city-networks-(paris|shanghai|la|london))$ ||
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
  city-networks-paris | city-networks-shanghai | city-networks-la | city-networks-london)
    dataset=city_networks
    runner=run_city_networks_exp
    city="${suite#city-networks-}"
    city_phase="${city_phase:-preliminary}"
    city_backbone="${city_backbone:-graphgps}"
    if [[ ! "${city_phase}" =~ ^(preliminary|profile|diagnostics|comparison)$ ]]; then
      printf 'Choose a City-Networks phase: preliminary, profile, diagnostics or comparison.\n' >&2
      exit 2
    fi
    if [[ ! "${city_backbone}" =~ ^(graphgps|products)$ ]]; then
      printf 'Choose the graphgps or products City-Networks backbone.\n' >&2
      exit 2
    fi
    if [[ "${city_backbone}" == graphgps && ("${city_random_walk_pe}" == true || "${city_no_gcn}" == true) ]]; then
      printf '%s\n' '--random-walk-pe and --no-gcn require --backbone products.' >&2
      exit 2
    fi
    if [[ -n "${city_log_steps}" && ("${city_phase}" != diagnostics || ! "${city_log_steps}" =~ ^[1-9][0-9]*$) ]]; then
      printf '%s\n' '--tensorboard-log-steps requires the City-Networks diagnostics phase and a positive interval.' >&2
      exit 2
    fi
    if [[ -n "${city_quark_loss_weight}" ]]; then
      if [[ ! "${city_quark_loss_weight}" =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?$ ||
        (-n "${method}" && "${method}" != quark) ]]; then
        printf '%s\n' '--quark-routing-loss-weight requires QuARK and a nonnegative number.' >&2
        exit 2
      fi
    fi
    if [[ "${city_phase}" == comparison ]]; then
      if [[ "${city_backbone}" == graphgps && -n "${city_patience_epochs}" ]]; then
        printf 'GraphGPS comparisons require early stopping to be disabled.\n' >&2
        exit 2
      elif [[ "${city_backbone}" == products && -z "${city_epochs}" ]]; then
        printf 'Products-style City-Networks comparisons require an explicit --num-epochs.\n' >&2
        exit 2
      fi
    fi
    epochs="${city_epochs}"
    if [[ (-n "${epochs}" && ! "${epochs}" =~ ^[1-9][0-9]*$) ||
      (-n "${city_validation}" && ! "${city_validation}" =~ ^[1-9][0-9]*$) ]]; then
      printf 'City-Networks epoch count and validation cadence must be positive integers.\n' >&2
      exit 2
    fi
    if [[ -n "${city_patience_epochs}" &&
      ("${city_stop_disabled}" == true || ! "${city_patience_epochs}" =~ ^[1-9][0-9]*$) ]]; then
      printf '%s\n' '--patience-epochs requires a positive interval and early stopping enabled.' >&2
      exit 2
    fi
    if [[ "${city_backbone}" == products && "${city_stop_disabled}" == false &&
      "${city_phase}" =~ ^(preliminary|diagnostics)$ ]]; then
      city_patience_epochs="${city_patience_epochs:-50}"
    fi
    stopping=(--disable-early-stopping)
    if [[ -n "${city_patience_epochs}" ]]; then
      stopping=(--patience-epochs "${city_patience_epochs}" --patience-min-epochs 0)
    fi
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac

if [[ "${dataset}" != city_networks &&
  (-n "${city_backbone}${city_phase}${city_epochs}${city_validation}${city_log_steps}${city_patience_epochs}${city_quark_loss_weight}" ||
  "${city_stop_disabled}" == true || "${city_random_walk_pe}" == true || "${city_no_gcn}" == true) ]]; then
  usage >&2
  exit 2
fi

run_set="${RUN_SET_NAME:-${suite}_$(date -u +%Y%m%dT%H%M%SZ)}"
if [[ ! "${run_set}" =~ ^[[:alnum:]][[:alnum:]_.-]*$ ]]; then
  printf 'RUN_SET_NAME must be a single directory name beginning with a letter or digit.\n' >&2
  exit 2
fi
experiments_dir="${QUA_OUT_DIR}/experiments/${run_set}"
if [[ "${dataset}" == city_networks ]]; then
  experiments_dir="${QUA_OUT_DIR}/experiments/city-networks/${city}/${city_phase}/${run_set}"
fi
if [[ "${dry_run}" == false ]]; then
  mkdir -p -- "$(dirname -- "${experiments_dir}")"
  mkdir -- "${experiments_dir}"
  printf 'Results directory: %s\n' "${experiments_dir}"
fi

run_variant() {
  local variant="$1" label="$2" seed="$3" repeats="$4"
  shift 4
  local -a budget=()
  if [[ -n "${seed}" ]]; then
    budget+=(--seed "${seed}")
  fi
  budget+=(--num-experiments "${repeats}")
  if [[ -n "${epochs}" ]]; then
    budget+=(--num-epochs "${epochs}")
  fi
  local -a command=(
    poetry run python -m "quark_attention.benchmarks.gnn.run_scripts.${runner}"
    --config "${dataset}.${dataset}_${variant}"
    "${budget[@]}"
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
  city-networks-paris | city-networks-shanghai | city-networks-la | city-networks-london)
    repeats=1
    city_seed=""
    if [[ "${city_phase}" == comparison ]]; then
      repeats=3
      city_seed=52
    fi
    logging=(--disable-tensorboard)
    if [[ "${city_phase}" == preliminary || ("${city_phase}" == comparison && "${city_backbone}" == graphgps) ]]; then
      logging=(--tensorboard-log-steps 0)
    elif [[ "${city_phase}" == diagnostics ]]; then
      logging=()
      if [[ -n "${city_log_steps}" || "${city_backbone}" == products ]]; then
        logging=(--tensorboard-log-steps "${city_log_steps:-10}")
      fi
    fi
    model_options=()
    if [[ -n "${city_validation}" ]]; then
      model_options+=(--validate-every-epochs "${city_validation}")
    fi
    if [[ "${city_backbone}" == graphgps && "${city_phase}" =~ ^(preliminary|diagnostics)$ ]]; then
      model_options+=(--evaluate-test)
    fi
    if [[ "${city_random_walk_pe}" == true ]]; then
      model_options+=(--random-walk-pe)
    fi
    if [[ "${city_no_gcn}" == true ]]; then
      model_options+=(--no-gcn)
    fi
    failed=0
    for variant in "${methods[@]}"; do
      method_options=()
      if [[ "${variant}" == quark && -n "${city_quark_loss_weight}" ]]; then
        method_options=(--quark-routing-loss-weight "${city_quark_loss_weight}")
      fi
      if ! run_variant "${variant}" "${variant}" "${city_seed}" "${repeats}" \
        --city "${city}" --phase "${city_phase}" --backbone "${city_backbone}" \
        "${logging[@]}" "${model_options[@]}" "${method_options[@]}"; then
        failed=1
      fi
    done
    exit "${failed}"
    ;;
esac

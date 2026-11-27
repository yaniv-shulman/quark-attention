#!/usr/bin/env bash

# Source this file to export paths for the experiment and paper commands.
QUA_REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)" || return
export QUA_REPO_DIR
export QUA_DATA_DIR="${QUA_DATA_DIR:-${QUA_REPO_DIR}/data}"
export QUA_OUT_DIR="${QUA_OUT_DIR:-${QUA_REPO_DIR}/out}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"

# Anchor relative overrides at the checkout even when invoked from elsewhere.
[[ "${QUA_DATA_DIR}" == /* ]] || QUA_DATA_DIR="${QUA_REPO_DIR}/${QUA_DATA_DIR}"
[[ "${QUA_OUT_DIR}" == /* ]] || QUA_OUT_DIR="${QUA_REPO_DIR}/${QUA_OUT_DIR}"

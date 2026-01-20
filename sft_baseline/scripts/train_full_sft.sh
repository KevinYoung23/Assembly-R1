#!/bin/bash
set -euo pipefail

if [[ -z "${LLAMAF_HOME:-}" ]]; then
  echo "Please set LLAMAF_HOME to the root of your LLaMA-Factory clone (see README)."
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
CONFIG_PATH="${CONFIG_PATH:-${ROOT_DIR}/cfg/qwen2vl_full_sft.yaml}"

pushd "$LLAMAF_HOME" >/dev/null
llamafactory-cli train "$CONFIG_PATH" "$@"
popd >/dev/null

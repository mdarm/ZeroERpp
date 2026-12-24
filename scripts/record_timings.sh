#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if (( $# == 0 )); then set -- --evidence-only; fi
exec "${PYTHON:-python3}" -u -m utils.record_timings "$@"

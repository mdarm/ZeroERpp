#!/usr/bin/env bash
# Install and verify original benchmark inputs from the published Zenodo version.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
exec "${PYTHON:-python3}" -u main_zeroer.py download "$@"

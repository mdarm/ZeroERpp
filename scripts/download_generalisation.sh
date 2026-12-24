#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if (( $# )); then
    echo "Usage: bash scripts/download_generalisation.sh" >&2
    exit 2
fi
cache=downloads/generalisation-v1
python=${PYTHON:-python3}
"$python" -u -m data.generalisation_release download --output-dir "$cache"
exec "$python" -u -m data.generalisation_release unpack --source-dir "$cache" \
    --run-dir data/generalisation-inputs/vectors

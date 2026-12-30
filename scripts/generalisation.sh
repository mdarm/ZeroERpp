#!/usr/bin/env bash
# Run all fixed rules or use --magellan-only for the ten baseline fits.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
exec "${PYTHON:-python3}" -u -m exp.replay_generalisation \
    --download-vectors --download-original "$@"

#!/usr/bin/env bash
set -euo pipefail

usage="Usage: bash scripts/reviewer_example.sh [--data-dir PATH]"
data_dir=
while (( $# )); do
    case "$1" in
        -h|--help) echo "$usage"; exit 0 ;;
        --data-dir)
            if (( $# < 2 )) || [[ $2 == -* ]]; then echo "$usage" >&2; exit 2; fi
            data_dir=$2
            shift 2 ;;
        --data-dir=*) data_dir=${1#*=}; shift ;;
        *) echo "$usage" >&2; exit 2 ;;
    esac
done
if [[ -n $data_dir && $data_dir != /* ]]; then data_dir="$PWD/$data_dir"; fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

mkdir -p results/reviewer-example
output=$(mktemp -d results/reviewer-example/run-XXXXXXXX)
common=(--data-dir "${data_dir:-$output/inputs}" --output-dir "$output")
dataset=(--datasets fodors_zagats)
primary=("${dataset[@]}" --scope primary)
encoder=codefuse-ai_F2LLM-v2-4B
python=${PYTHON:-python3}

run_stage() {
    echo "$1"
    if ! "$python" -u main_zeroer.py "$@" "${common[@]}" >> "$output/run.log" 2>&1; then
        echo "$1 failed. See $output/run.log" >&2
        return 1
    fi
}

echo "Fodors–Zagats reviewer run in $output"
run_stage download "${dataset[@]}" --models "$encoder"
run_stage verify-data "${dataset[@]}" --models "$encoder"
run_stage prepare "${primary[@]}" --panels "single:$encoder"
run_stage blocking "${dataset[@]}" --models tencent_KaLM-Embedding-Gemma3-12B-2511
run_stage match "${primary[@]}" --panels "single:$encoder"
run_stage baselines "${primary[@]}"
run_stage report
exec "$python" -m utils.reviewer_checks "$output/reports"

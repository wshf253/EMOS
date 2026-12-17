#!/usr/bin/env bash
# Usage: CUDA_VISIBLE_DEVICES=0 bash research/experiments/run_navigation.sh [FIRST [LAST]]
# Inclusive episode IDs. No arguments runs episode 0 only.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
first=${1-0}
last=${2-$first}
if (( $# > 2 )) || [[ ! $first =~ ^(0|[1-9][0-9]*)$ || ! $last =~ ^(0|[1-9][0-9]*)$ ]] || (( first > last )); then
    echo "Usage: bash $0 [FIRST [LAST]] (nonnegative IDs, FIRST <= LAST)" >&2
    exit 2
fi
if [[ ! -x .venv/bin/python ]]; then
    echo "Missing EMOS .venv/bin/python. Check your uv environment." >&2
    exit 1
fi

mkdir -p research/logs/navigation
total=$((4 * (last - first + 1)))
count=0
for ((ep=first; ep<=last; ep++)); do
    for agent in 0 1; do
        for target in 0 1; do
            trial="ep${ep}_agent${agent}_target${target}"
            echo "[$((++count))/$total] $trial"
            .venv/bin/python -u research/experiments/01_forced_navigation.py \
                --episode "$ep" --agent "$agent" --target "$target" \
                2>&1 | tee "research/logs/navigation/$trial.log"
        done
    done
done
echo "Completed $count trials. Results in research/results/navigation/"

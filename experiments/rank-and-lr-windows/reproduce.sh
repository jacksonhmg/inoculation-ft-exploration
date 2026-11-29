#!/usr/bin/env bash
# Run from the registered project checkout with the collected run indexes and artifacts.
set -euo pipefail

config=configs/rank-and-lr-windows
selection="$config/selection.json"
data=data/rank-and-lr-windows
results=analysis/results/rank-and-lr-windows

analyze() {
    local module="$1"
    shift
    uv run --frozen python -m "analysis.$module" "$@"
}

case "${1:-}" in
    exploration)
        out="$results/exploration"
        analyze rank_window_exploration "$selection" "$data/exploratory-judgments.json" "$out"
        analyze plot_rank_windows "$out/original-counts.csv" "$out"
        analyze plot_rank_window_spans "$out" "$out"
        analyze rank_window_training --grid "$config/stage1.json" "$config"/stage2-*.json --out "$out"
        ;;
    confirmation)
        out="$results/confirmation"
        analyze rank_window_confirmed "$selection" "$out"
        analyze rank_window_edges "$out/confirmation-viability-by-seed.csv" "$selection" "$out/boundary-replications.csv"
        analyze plot_rank_confirmation "$out/confirmation-aggregate.csv" "$selection" "$out"
        analyze rank_window_training --grid "$config/stage1.json" "$config"/stage2-*.json --selection "$selection" --out "$out"
        analyze rank_window_selected_tables "$selection" "$out"
        evidence=experiments/rank-and-lr-windows/execution
        analyze rank_window_label_audit --runs "$evidence/response-producing-runs.json" --freeze-runs "$config" \
            --queue "$data/blind-repeat-questions-and-answers.jsonl" --repeat-labels "$data/repeat.json" \
            --out "$evidence/blind-repeat-result.json"
        ;;
    *)
        echo "Usage: bash $0 {exploration|confirmation}" >&2
        exit 2
        ;;
esac

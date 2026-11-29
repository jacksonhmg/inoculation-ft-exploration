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
    common-screen)
        out="$results/common-screen"
        analyze rank_window_common_grid "$out"
        analyze rank_window_question_resampling "$results/exploration/original-responses.jsonl.gz" "$out"
        ;;
    initial-rank-screen)
        analyze rank_window_initial_grid "$results/initial-rank-screen"
        ;;
    exploration)
        out="$results/exploration"
        analyze rank_window_exploration "$selection" "$data/exploratory-judgments.json" "$out"
        analyze rank_window_label_conflicts "$out/original-responses.jsonl.gz" \
            experiments/rank-and-lr-windows/execution/exploratory-exact-pair-consistency.json
        analyze plot_rank_windows "$out/original-counts.csv" "$out"
        analyze plot_rank_window_spans "$out" "$out"
        analyze rank_window_training --grid "$config/stage1.json" "$config"/stage2-*.json --out "$out"
        ;;
    confirmation)
        out="$results/confirmation"
        analyze rank_window_confirmed "$selection" "$out"
        analyze rank_window_final_cell "$results/confirmation-through-83/confirmation-responses.jsonl.gz" "$out/confirmation-responses.jsonl.gz" "$out"
        analyze rank_window_edges "$out/confirmation-viability-by-seed.csv" "$selection" "$out/boundary-replications.csv"
        analyze plot_rank_confirmation "$out/confirmation-aggregate.csv" "$selection" "$out"
        analyze rank_window_training --grid "$config/stage1.json" "$config"/stage2-*.json --selection "$selection" --out "$out"
        analyze rank_window_selected_tables "$selection" "$out"
        evidence=experiments/rank-and-lr-windows/execution
        analyze rank_window_native_sources "$out/confirmation-responses.jsonl.gz" "$out/native-inputs" "$evidence/native-partition-parity.json"
        analyze rank_window_source_audit "$evidence/response-producing-runs.json" "$evidence/confirmed-source-parity.json"
        analyze rank_window_label_audit --runs "$evidence/response-producing-runs.json" --freeze-runs "$config" \
            --queue "$data/blind-repeat-questions-and-answers.jsonl" --repeat-labels "$data/repeat.json" \
            --out "$evidence/blind-repeat-result.json"
        analyze rank_window_review_sensitivity "$data/direct.json" "$data/repeat.json" \
            "$results/exploration/original-responses.jsonl.gz" "$out/confirmation-responses.jsonl.gz" \
            "$out/blind-repeat-endpoint-sensitivity.csv"
        ;;
    *)
        echo "Usage: bash $0 {common-screen|initial-rank-screen|exploration|confirmation}" >&2
        exit 2
        ;;
esac

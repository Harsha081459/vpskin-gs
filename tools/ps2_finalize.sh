#!/usr/bin/env bash
# After ps2_rerun.sh: LPIPS-AlexNet for every People-Snapshot run, then the per-subject real-video tables.
set -uo pipefail
ROOT="$HOME/ps2_vpskin"; SUM="$ROOT/logs/PS2_SUMMARY.md"
export PATH="$ROOT/env/bin:$PATH"; cd "$ROOT/vpskin-gs"
while ! grep -q PSR2_DONE "$SUM"; do sleep 120; done
python tools/lpips_alex.py output/ps output/psr > "$ROOT/logs/lpips_alex.log" 2>&1
mkdir -p results/real
python tools/ps_summary.py ps > results/real/ps_original_poses.md
python tools/ps_summary.py psr > results/real/ps_refined_poses.md
python tools/aggregate.py > "$ROOT/logs/aggregate_final.log" 2>&1
echo "FINAL_DONE $(date)" >> "$SUM"

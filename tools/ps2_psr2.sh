#!/usr/bin/env bash
# Refined-pose People-Snapshot from scratch (all 610 refined fits present), run alongside the original-pose rerun
# (two 2.5 GB jobs on the 16 GB GPU). Writes PSR2_DONE once both are finished.
set -uo pipefail
ROOT="$HOME/ps2_vpskin"; REPO="$ROOT/vpskin-gs"; RAW="$ROOT/raw"; SUM="$ROOT/logs/PS2_SUMMARY.md"
note() { echo "- $(date '+%m-%d %H:%M') $*" | tee -a "$SUM"; }
SUBJ="male-3-casual male-4-casual female-3-casual female-4-casual"
export PATH="$ROOT/env/bin:$PATH"; export VPSKIN_PORT=6019; cd "$REPO"
P="--pose_bank data/poses/pose_bank_reg.npy --motions data/poses/test_motions.npz"
note "refined poses: $(find "$RAW/animnerf_poses" -name '*.npz' -size +0 | wc -l) / $(wc -l < "$RAW/animnerf_ids.tsv")"
STALE="$ROOT/stale_psr_partial"; mkdir -p "$STALE"
[ -f data/people_snapshot_refined/female-4-casual/split.json ] || { for d in data/ps_poses data/people_snapshot_refined output/psr; do [ -e "$d" ] && mv "$d" "$STALE/$(echo $d | tr / _)"; done; }
for s in $SUBJ; do
  [ -f "data/people_snapshot_refined/$s/split.json" ] && continue
  python tools/animnerf_to_npz.py --raw "$RAW/people_snapshot_public/$s" --refined "$RAW/animnerf_poses/$s" \
      --out "data/ps_poses/$s.npz" >> "$ROOT/logs/prep_refined2.log" 2>&1
  python tools/prep_peoplesnapshot.py --root "$RAW/people_snapshot_public" --subject "$s" \
      --poses_npz "data/ps_poses/$s.npz" --out "data/people_snapshot_refined/$s" >> "$ROOT/logs/prep_refined2.log" 2>&1
done
note "refined convert 2: $(grep 'refined of' "$ROOT/logs/prep_refined2.log" | cut -d: -f2 | tr '\n' ';')"
python tools/run_experiments.py --datasets psr --variants B0 A6 $P > "$ROOT/logs/real_psr2_key.log" 2>&1
note "PSR2 B0/A6: $(grep failures: "$ROOT/logs/real_psr2_key.log" | tail -1)"
python tools/run_experiments.py --datasets psr --variants B1 A1 A2 A3 A3n A4 A7 $P > "$ROOT/logs/real_psr2_rest.log" 2>&1
note "PSR2 rest: $(grep failures: "$ROOT/logs/real_psr2_rest.log" | tail -1)"
while pgrep -u "$USER" -f "run_experiments.py --datasets ps --variants" > /dev/null; do sleep 60; done
note "PS rerun (retries): $(grep failures: "$ROOT/logs/real_ps_rerun.log" | tail -1)"
# final idempotent sweep (finished runs are skipped): catches runs lost to the port clash at 15:21
python tools/run_experiments.py --datasets ps psr --variants all $P > "$ROOT/logs/real_final_sweep.log" 2>&1
note "final sweep ps+psr: $(grep failures: "$ROOT/logs/real_final_sweep.log" | tail -1)"
python tools/aggregate.py > "$ROOT/logs/aggregate_psr2.log" 2>&1
echo "PSR2_DONE $(date)" >> "$SUM"

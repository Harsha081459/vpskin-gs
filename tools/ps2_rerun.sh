#!/usr/bin/env bash
# Second pass on People-Snapshot: finish the runs that hit the rasterizer race (run_experiments now retries),
# then redo the refined-pose dataset once ALL refined fits are downloaded (the first pass had 409/610, so
# about half the split frames kept the original poses; those outputs are set aside, not used).
#   setsid nohup bash vpskin-gs/tools/ps2_rerun.sh > logs/ps2_rerun.out 2>&1 < /dev/null &
set -uo pipefail
ROOT="$HOME/ps2_vpskin"; REPO="$ROOT/vpskin-gs"; RAW="$ROOT/raw"; SUM="$ROOT/logs/PS2_SUMMARY.md"
note() { echo "- $(date '+%m-%d %H:%M') $*" | tee -a "$SUM"; }
SUBJ="male-3-casual male-4-casual female-3-casual female-4-casual"
export PATH="$ROOT/env/bin:$PATH"; cd "$REPO"
P="--pose_bank data/poses/pose_bank_reg.npy --motions data/poses/test_motions.npz"

python tools/run_experiments.py --datasets ps --variants all $P > "$ROOT/logs/real_ps_rerun.log" 2>&1
note "PS rerun (retries): $(grep failures: "$ROOT/logs/real_ps_rerun.log" | tail -1)"

while ! grep -q DL_DONE "$ROOT/logs/dl_rest.out" 2>/dev/null; do sleep 120; done
want=$(wc -l < "$RAW/animnerf_ids.tsv"); have=$(find "$RAW/animnerf_poses" -name '*.npz' -size +0 | wc -l)
note "refined poses: $have / $want"
[ "$have" -ge "$want" ] || { note "PSR2 aborted: refined poses incomplete"; echo "PSR2_DONE (aborted) $(date)" >> "$SUM"; exit 1; }

STALE="$ROOT/stale_psr_partial"; mkdir -p "$STALE"
for d in data/ps_poses data/people_snapshot_refined output/psr; do [ -e "$d" ] && mv "$d" "$STALE/$(echo $d | tr / _)"; done
for s in $SUBJ; do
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
python tools/aggregate.py > "$ROOT/logs/aggregate_psr2.log" 2>&1
echo "PSR2_DONE $(date)" >> "$SUM"

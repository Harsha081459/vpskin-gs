#!/usr/bin/env bash
# People-Snapshot with Anim-NeRF-refined poses (the 3DGS-Avatar protocol), unattended and idempotent:
# download the per-frame fits -> merge -> convert -> wait for the original-pose run -> train/eval -> aggregate.
#   setsid nohup bash vpskin-gs/tools/ps2_refined.sh > logs/ps2_refined.out 2>&1 < /dev/null &
set -uo pipefail
ROOT="$HOME/ps2_vpskin"; REPO="$ROOT/vpskin-gs"; RAW="$ROOT/raw"; SUM="$ROOT/logs/PS2_SUMMARY.md"
note() { echo "- $(date '+%m-%d %H:%M') $*" | tee -a "$SUM"; }
SUBJ="male-3-casual male-4-casual female-3-casual female-4-casual"

# 1. download (IDs listed from the public folder linked in 3DGS-Avatar's README), with retries
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate ps1face
cd "$RAW/animnerf_poses"
for attempt in 1 2 3; do
  fail=0
  while IFS=$'\t' read -r s id name; do
    mkdir -p "$s"; [ -s "$s/$name" ] || gdown -q "$id" -O "$s/$name" 2>/dev/null || { fail=$((fail+1)); sleep 5; }
  done < "$RAW/animnerf_ids.tsv"
  [ "$fail" = 0 ] && break
  sleep 300
done
note "refined poses: $(cut -f1 "$RAW/animnerf_ids.tsv" | sort | uniq -c | tr '\n' ' ') listed; $(find . -name '*.npz' -size +0 | wc -l) downloaded; last-pass failures $fail"
conda deactivate

# 2. merge + convert
export PATH="$ROOT/env/bin:$PATH"; cd "$REPO"
for s in $SUBJ; do
  [ -f "data/ps_poses/$s.npz" ] || python tools/animnerf_to_npz.py --raw "$RAW/people_snapshot_public/$s" \
      --refined "$RAW/animnerf_poses/$s" --out "data/ps_poses/$s.npz" >> "$ROOT/logs/prep_refined.log" 2>&1
  [ -f "data/people_snapshot_refined/$s/split.json" ] || python tools/prep_peoplesnapshot.py \
      --root "$RAW/people_snapshot_public" --subject "$s" --poses_npz "data/ps_poses/$s.npz" \
      --out "data/people_snapshot_refined/$s" >> "$ROOT/logs/prep_refined.log" 2>&1
done
note "refined convert: $(grep -c 'frames, train' "$ROOT/logs/prep_refined.log") subjects; $(grep 'refined of' "$ROOT/logs/prep_refined.log" | cut -d: -f2 | tr '\n' ';')"

# 3. wait for the original-pose run (one job on the GPU at a time)
while pgrep -u "$USER" -f run_ps.sh > /dev/null; do sleep 120; done

# 4. key pair first, then the remaining variants
P="--pose_bank data/poses/pose_bank_reg.npy --motions data/poses/test_motions.npz"
python tools/run_experiments.py --datasets psr --variants B0 A6 $P > "$ROOT/logs/real_psr_key.log" 2>&1
note "PS-refined B0/A6: $(grep failures: "$ROOT/logs/real_psr_key.log" | tail -1)"
python tools/run_experiments.py --datasets psr --variants B1 A1 A2 A3 A3n A4 A7 $P > "$ROOT/logs/real_psr_rest.log" 2>&1
note "PS-refined rest: $(grep failures: "$ROOT/logs/real_psr_rest.log" | tail -1)"
python tools/aggregate.py > "$ROOT/logs/aggregate_psr.log" 2>&1
echo "PSR_DONE $(date)" >> "$SUM"

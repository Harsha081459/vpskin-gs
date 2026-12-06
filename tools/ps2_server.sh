#!/usr/bin/env bash
# PS2 end to end on the lab server (unattended, idempotent: rerun after any failure, finished steps are skipped).
#   cd ~/ps2_vpskin && nohup bash vpskin-gs/tools/ps2_server.sh > logs/ps2.log 2>&1 &
# Progress / results: ~/ps2_vpskin/logs/PS2_SUMMARY.md, vpskin-gs/results/tables.md, results/runs.csv
#
# Data with NO extra registration (already on this account, from the ECON downloads with the user's login):
#   SMPL neutral : ~/ps1_3dcv/repos/ECON/data/HPS/pymafx_data/smpl/SMPL_NEUTRAL.pkl
#   pose prior   : ~/ps1_3dcv/repos/ECON/data/HPS/pymafx_data/gmm_08.pkl  (SMPLify GMM fitted on CMU; replaces AMASS)
# Optional real data, used only if present: data/people_snapshot/<subject> (E2), data/zju_mocap_refine/<subject> (E1/E3).
set -uo pipefail
ROOT="$HOME/ps2_vpskin"
REPO="$ROOT/vpskin-gs"
LOG="$ROOT/logs"
SUM="$LOG/PS2_SUMMARY.md"
HPS="${HPS:-$HOME/ps1_3dcv/repos/ECON/data/HPS/pymafx_data}"   # folder with smpl/SMPL_NEUTRAL.pkl and gmm_08.pkl
ENVP="$ROOT/env"
SUBJ="subj0 subj1 subj2"
mkdir -p "$LOG"
note() { echo "- $(date '+%m-%d %H:%M') $*" | tee -a "$SUM"; }
gpu() { nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader | tr '\n' ' '; }
echo "# PS2 run $(date)" >> "$SUM"
note "start: GPU $(gpu)"

# 1. env (micromamba, torch 2.1 + cu121, GauHuman CUDA extensions for sm_89) ------------------------------
if [ ! -x "$ENVP/bin/python" ] || ! "$ENVP/bin/python" -c "import diff_gaussian_rasterization, simple_knn" 2>/dev/null; then
  TORCH_CUDA_ARCH_LIST="8.9" bash "$REPO/tools/setup_local_env.sh" "$ENVP" > "$LOG/env.log" 2>&1 \
    || { note "1 env FAILED: $(grep -n -m1 -iE 'error' "$LOG/env.log" | cut -c1-300)"; exit 1; }
fi
export PATH="$ENVP/bin:$PATH"
PY="$ENVP/bin/python"
note "1 env OK: $($PY -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0))')"
cd "$REPO"

# 2. SMPL (plain-numpy copy) + motion prior --------------------------------------------------------------
mkdir -p assets
[ -f assets/SMPL_NEUTRAL.pkl ] || $PY tools/clean_smpl.py "$HPS/smpl/SMPL_NEUTRAL.pkl" assets/SMPL_NEUTRAL.pkl > "$LOG/data.log" 2>&1
[ -f data/poses/test_motions.npz ] || $PY tools/make_gmm_motions.py --gmm "$HPS/gmm_08.pkl" --out data/poses >> "$LOG/data.log" 2>&1
[ -f assets/SMPL_NEUTRAL.pkl ] && [ -f data/poses/test_motions.npz ] || { note "2 data FAILED (see logs/data.log)"; exit 1; }
note "2 data OK: $(tail -1 "$LOG/data.log")"

# 3. synthetic 3D-GT subjects (E4), one body shape per seed ------------------------------------------------
i=0
for s in $SUBJ; do
  [ -f "data/synthetic/$s/split_val.json" ] || $PY tools/make_synthetic.py --smpl assets/SMPL_NEUTRAL.pkl \
      --motions data/poses --out "data/synthetic/$s" --seed $i >> "$LOG/synthetic.log" 2>&1 \
      || note "3 synthetic $s FAILED: $(grep -n -m1 -E 'Error|error' "$LOG/synthetic.log")"
  i=$((i+1))
done
note "3 synthetic: $(ls -d data/synthetic/*/ 2>/dev/null | wc -l) subjects"

# 4. GPU smoke on the real data (one short B0 run) before the long sweep ---------------------------------
P="--pose_bank data/poses/pose_bank_reg.npy --motions data/poses/test_motions.npz"
$PY tools/run_experiments.py --datasets synthetic --subjects subj0 --variants B0 A6 --iters 100 $P --no_motion \
    > "$LOG/smoke.log" 2>&1 && note "4 smoke OK" || { note "4 smoke FAILED: $(grep -n -m1 -E 'Error|error' "$LOG/smoke.log")"; exit 1; }
rm -rf output/synthetic/B0_subj0_s0 output/synthetic/A6_subj0_s0     # smoke outputs must not be mistaken for 1200-it runs

# 5. sensitivity sweep (validation split only), then 6. the frozen ablation on test -------------------------
$PY tools/run_experiments.py --sweep $P > "$LOG/sweep.log" 2>&1; note "5 sweep: $(grep 'failures:' "$LOG/sweep.log" | tail -1)"
$PY tools/run_experiments.py --datasets synthetic --subjects $SUBJ --variants all $P > "$LOG/ablation.log" 2>&1
note "6 ablation (synthetic, 9 variants x 3 subjects): $(grep 'failures:' "$LOG/ablation.log" | tail -1)"
$PY tools/run_experiments.py --datasets synthetic --subjects $SUBJ --variants B0 A6 --seeds 1 2 $P > "$LOG/seeds.log" 2>&1
note "6 seeds B0/A6: $(grep 'failures:' "$LOG/seeds.log" | tail -1)"

# 7. real video, only if the data is there ----------------------------------------------------------------
for ds in ps zju; do
  d=$([ $ds = ps ] && echo data/people_snapshot || echo data/zju_mocap_refine)
  if [ -d "$d" ] && [ -n "$(ls "$d" 2>/dev/null)" ]; then
    $PY tools/run_experiments.py --datasets $ds --variants all $P > "$LOG/real_$ds.log" 2>&1
    note "7 $ds: $(grep 'failures:' "$LOG/real_$ds.log" | tail -1)"
  else
    note "7 $ds skipped: no $d"
  fi
done

# 8. tables + figures ---------------------------------------------------------------------------------------
$PY tools/aggregate.py > "$LOG/aggregate.log" 2>&1 && note "8 aggregate OK -> results/tables.md" \
  || note "8 aggregate FAILED: $(grep -n -m1 -E 'Error|error' "$LOG/aggregate.log")"
note "end: GPU $(gpu)"
echo "PS2_DONE $(date)" | tee -a "$SUM"

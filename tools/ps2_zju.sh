#!/usr/bin/env bash
# ZJU-MoCap (GauHuman's protocol) on the lab server. Unattended and idempotent: rerun after any failure,
# finished runs are skipped by run_experiments.py.
#   cd ~/ps2_vpskin && nohup bash vpskin-gs/tools/ps2_zju.sh /path/to/zju_tars "A3n A7 A4 B1" > logs/zju.log 2>&1 &
# Arg 1: folder holding CoreView_<id>.tar.gz (or already-unpacked CoreView_<id>/ folders).
# Arg 2: variants to run, in order (default: all nine). Each variant runs on all six subjects before the next.
# Needs the env, assets/SMPL_NEUTRAL.pkl and data/poses/ that ps2_server.sh already created.
# Result: ~/ps2_vpskin/zju_results.tar.gz (metrics, logs and cost log only; no images, no licensed data).
set -uo pipefail
SRC="${1:?folder with CoreView_*.tar.gz}"
VARIANTS="${2:-B0 A6 A3 A2 A1 B1 A4 A7 A3n}"
ROOT="$HOME/ps2_vpskin"; REPO="$ROOT/vpskin-gs"; LOG="$ROOT/logs"; RAW="$ROOT/zju_raw"
SUBJ="377 386 387 392 393 394"
mkdir -p "$LOG" "$RAW"
export PATH="$ROOT/env/bin:$PATH"; export VPSKIN_PORT="${VPSKIN_PORT:-6029}"
note() { echo "- $(date '+%m-%d %H:%M') $*" | tee -a "$LOG/ZJU_SUMMARY.md"; }
cd "$REPO"

# 0. checks: our files exist, a GPU with room, disk space --------------------------------------------------
[ -f assets/SMPL_NEUTRAL.pkl ] && [ -f data/poses/test_motions.npz ] || { note "missing SMPL/poses: run ps2_server.sh step 2 first"; exit 1; }
python -c "import diff_gaussian_rasterization, simple_knn" || { note "CUDA extensions missing in $ROOT/env"; exit 1; }
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | sort -n | tail -1)
[ "${FREE:-0}" -ge 6000 ] || { note "only ${FREE} MiB GPU memory free; another job is using the GPU, try later"; exit 1; }
note "start: GPU free ${FREE} MiB, disk $(df -h "$ROOT" | awk 'NR==2{print $4}') free, variants: $VARIANTS"

# 1. unpack and lay out the six subjects -------------------------------------------------------------------
mkdir -p data/zju_mocap_refine
for s in $SUBJ; do
  [ -f "data/zju_mocap_refine/my_$s/annots.npy" ] && continue
  if [ ! -d "$RAW/CoreView_$s" ]; then
    if [ -d "$SRC/CoreView_$s" ]; then ln -sfn "$(readlink -f "$SRC/CoreView_$s")" "$RAW/CoreView_$s"
    else tar xzf "$SRC/CoreView_$s.tar.gz" -C "$RAW" || { note "unpack CoreView_$s FAILED"; exit 1; }; fi
  fi
  python tools/zju_prepare.py --src "$RAW/CoreView_$s" --dst "data/zju_mocap_refine/my_$s" >> "$LOG/zju_prepare.log" 2>&1 \
    || { note "prepare my_$s FAILED (logs/zju_prepare.log)"; exit 1; }
done
python tools/make_splits.py --zju_root data/zju_mocap_refine --out configs/splits >> "$LOG/zju_prepare.log" 2>&1
note "1 data OK: $(ls data/zju_mocap_refine | tr '\n' ' ')"

# 2. experiments, one variant at a time over all subjects --------------------------------------------------
for v in $VARIANTS; do
  python tools/run_experiments.py --datasets zju --variants "$v" \
      --pose_bank data/poses/pose_bank_reg.npy --motions data/poses/test_motions.npz >> "$LOG/zju_runs.log" 2>&1 \
    && note "2 $v done" || note "2 $v had failures (logs/zju_runs.log); continuing"
  python tools/aggregate.py > /dev/null 2>&1
  # pack after every variant so whatever is finished can be sent back at any time
  (cd "$REPO" && { find -L output/zju -maxdepth 2 \( -name '*.json' -o -name cfg_args \); echo results; } > "$ROOT/.zju_pack")
  tar czf "$ROOT/zju_results.tar.gz" -C "$REPO" -T "$ROOT/.zju_pack" -C "$ROOT" logs/ZJU_SUMMARY.md logs/zju_runs.log 2>/dev/null
done
note "DONE. Send back: $ROOT/zju_results.tar.gz"

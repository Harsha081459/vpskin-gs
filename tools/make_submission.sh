#!/usr/bin/env bash
# Build the course submission zip from the committed repo (git archive: tracked files only, so no SMPL, prior,
# People-Snapshot or Anim-NeRF data can end up in it).
#   bash tools/make_submission.sh            -> ../submission/VPSkin_PS2_submission.zip
#   bash tools/make_submission.sh --worktree -> same, from the uncommitted working tree (a preview, not for handing in)
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"; OUT="$REPO/../submission"; NAME="VPSkin_PS2_submission"
cd "$REPO"
STAGE="$(mktemp -d)"; mkdir -p "$STAGE/$NAME" "$OUT"
if [ "${1:-}" = "--worktree" ]; then
  COMMIT="$(git rev-parse --short HEAD) plus uncommitted changes"
  mkdir -p "$STAGE/$NAME/code"
  git ls-files -co --exclude-standard -- . ':!output' ':!data' | while IFS= read -r f; do [ -f "$f" ] && echo "$f"; done \
    | tar -cf - -T - | tar -x -C "$STAGE/$NAME/code"
else
  [ -z "$(git status --porcelain -- . ':!output' ':!data')" ] || { echo "commit first: working tree is dirty"; git status --short; exit 1; }
  COMMIT="$(git rev-parse --short HEAD)"
  git archive --format=tar --prefix="$NAME/code/" HEAD | tar -x -C "$STAGE"
fi
cp report/report.pdf "$STAGE/$NAME/VPSkin_report.pdf"
cp report/supplement.pdf "$STAGE/$NAME/VPSkin_supplement.pdf"
cp notebooks/vpskin_kaggle.ipynb "$STAGE/$NAME/"
cp -r results "$STAGE/$NAME/results"
cat > "$STAGE/$NAME/README_SUBMISSION.md" <<MD
# VP-Skin (AID 836, Problem Statement 2)

Team: Harsha Vardhan D (BT2024106), Vishal Sriram K (BT2024036), IIIT Bangalore.

| Deliverable | Where |
|---|---|
| Report (PDF, 5 pages incl. references) | \`VPSkin_report.pdf\` |
| Supplementary material (PDF) | \`VPSkin_supplement.pdf\` (also \`report/supplement.pdf\` in the repo) |
| GitHub repo | https://github.com/Harsha081459/vpskin-gs (branch \`vpskin\`, commit $COMMIT) |
| Kaggle/Colab notebook | \`vpskin_kaggle.ipynb\` |
| Code snapshot | \`code/\` (same commit as above) |
| Results (tables, per-run CSV, cost log, figures) | \`results/\` |

Reproduce: see \`code/README.md\` (one command: \`bash tools/ps2_server.sh\`; People-Snapshot: \`tools/ps2_psr2.sh\` then \`tools/ps2_finalize.sh\`;
ZJU-MoCap: \`tools/zju_prepare.py\` then \`tools/ps2_zju.sh\`).
Licensed data (SMPL, SMPLify prior, People-Snapshot, Anim-NeRF poses, ZJU-MoCap) is not included; the README says where to get it.
MD
( cd "$STAGE" && rm -f "$OUT/$NAME.zip" && python -c "import shutil,sys; shutil.make_archive(sys.argv[1], 'zip', '.', sys.argv[2])" "$OUT/$NAME" "$NAME" )
python - "$OUT/$NAME.zip" <<'PY'
import sys, zipfile
z = zipfile.ZipFile(sys.argv[1]); n = z.namelist()
bad = [f for f in n if f.lower().endswith((".pkl", ".npz", ".npy", ".pth", ".hdf5", ".ply"))]
print(f"{sys.argv[1]}: {len(n)} files, {sum(i.file_size for i in z.infolist())/1e6:.1f} MB unpacked; licensed-looking files: {bad or 'none'}")
PY

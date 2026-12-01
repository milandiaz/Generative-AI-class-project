#!/usr/bin/env bash
# Owner: Ashutosh - runs my part of SynthMotion in order (Linux / macOS). Stops on the first error.
#
#   cd code
#   bash run_pipeline.sh
#
# Needs step 1 (Milan) first: ../results/outputs/manifest/real_clips.csv and ../results/outputs/clips/real/*.npy
# Needs step 4 (Ziyi) before the motion check: ../results/outputs/synthetic/animatediff/qc.csv (already included).
# Finished work is reused, so the script can be run again after an interruption.
# Python comes from the active virtual environment. To use another one:  SYNTHMOTION_PY=/path/to/python bash run_pipeline.sh
set -euo pipefail
cd "$(dirname "$0")"
PY="${SYNTHMOTION_PY:-python}"
export PYTHONUTF8=1 PYTHONUNBUFFERED=1 GLOG_minloglevel=2

if [ ! -f ../results/outputs/manifest/real_clips.csv ]; then
  echo "Step 1 output not found. Run Milan's step1_prepare_data.py first (see README)." >&2
  exit 1
fi

run() {
  local label="$1"; shift
  echo ""
  echo ">>> $(date +%H:%M:%S)  $label"
  local start=$SECONDS
  "$PY" "$@"
  echo "<<< finished in $((SECONDS - start)) s"
}

run "step 2   find the body (MediaPipe)"        extract_pose.py
run "step 3   generate the new videos"          generate_videos.py
run "step 3b  same pose, four prompts"          generate_videos.py --same-pose-demo
if [ ! -f ../results/outputs/synthetic/animatediff/qc.csv ]; then
  echo "qc.csv not found. Run Ziyi's step4_quality_control.py first (see README)." >&2
  exit 1
fi
run "step 3c  check the motion"                 evaluate.py fidelity
run "step 3d  tables, figures, example videos"  evaluate.py results

echo ""
echo "Done. Tables and figures are in ../results, example videos in ../examples"

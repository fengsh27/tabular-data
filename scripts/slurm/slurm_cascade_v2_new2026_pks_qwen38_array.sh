#!/bin/bash
#SBATCH -J cascade_new2026_pks
#SBATCH --account PCON0100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 3:00:00
#SBATCH --array=0-12
#SBATCH -o cascade_new2026_pks-%A_%a.out
#SBATCH -e cascade_new2026_pks-%A_%a.err

########################################
# v2 per-unit cascade, LIVE, one pk_summary paper per array task, on the papers added
# 2026-11-25 (data/pk-summary-2026-11-25/). Arm A = qwen3.8:27b (simple prompt); Arm B / Tier 3 /
# judge = QWEN3.8-27B. Curation only: the dataset has no gold (ground truth still being
# finalised), so the driver prints n/a for F1. The per-paper combined table is copied to
#   /fs/scratch/PCON0100/feng1426/projects/playground/tabular-data-curated-data/2026-11-25/pk-summary/cascade_qwen38/<pmid>_cascade-qwen38.csv
# (collection naming, scored later against the ground truth) and mirrored to home.
#   ARM_B_MODE=pipeline   sbatch scripts/slurm/slurm_cascade_v2_new2026_pks_qwen38_array.sh   (default)
#   ARM_B_MODE=multiagent sbatch scripts/slurm/slurm_cascade_v2_new2026_pks_qwen38_array.sh
########################################

ARM_B_MODE="${ARM_B_MODE:-pipeline}"
WORK_TAG="${WORK_TAG:-}"
CURATED_SET="${CURATED_SET:-cascade_qwen38}"   # e.g. CURATED_SET=cascade_qwen38_ctxfix keeps a re-run apart
case "$ARM_B_MODE" in pipeline|multiagent) ;; *) echo "[ERROR] ARM_B_MODE must be pipeline or multiagent, got '$ARM_B_MODE'"; exit 2 ;; esac

PMIDS=(10417489 12634646 12709723 16765143 17380592 18394772 20118196 24989434 27180885 31371035 31532233 38841362 9643618)
PMID="${PMIDS[$SLURM_ARRAY_TASK_ID]}"

OLLAMA_SIF="/users/PCON0100/feng1426/ollama/ollama.sif"
OLLAMA_MODELS="/users/PCON0100/feng1426/ollama/models"
TABULAR_CODE_DIR="/users/PCON0100/feng1426/projects/github/tabular-data"
DATASET="new2026_pk_summary_qwen38"
CURATED="${CURATED:-/fs/scratch/PCON0100/feng1426/projects/playground/tabular-data-curated-data/2026-11-25/pk-summary}"   # override to keep a re-run in its own folder
MIRROR="${MIRROR:-/users/PCON0100/feng1426/projects/playground/tabular-data-curated-data/2026-11-25/pk-summary}"
JOB_TAG="${SLURM_JOB_NAME}_${ARM_B_MODE}${WORK_TAG}-${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}"
SCRATCH_DEST="/fs/scratch/PCON0100/feng1426/projects/tabular-data-jobs/out/curate_agent_cascade/${JOB_TAG}"

echo "========================================="
echo "[INFO] Array task $SLURM_ARRAY_TASK_ID -> PMID $PMID, on $(hostname)"
echo "========================================="
nvidia-smi

# One Ollama per job on its OWN port (see scripts/slurm/slurm_cascade_v2_pk_summary_array.sh).
OLLAMA_PORT=$((20000 + (SLURM_JOB_ID * 7 + ${SLURM_ARRAY_TASK_ID:-0} * 131) % 20000))
export OLLAMA_HOST="127.0.0.1:${OLLAMA_PORT}"
echo "[INFO] Launching Ollama server on ${OLLAMA_HOST}..."
apptainer exec --nv --env OLLAMA_MODELS="$OLLAMA_MODELS" --env OLLAMA_HOST="$OLLAMA_HOST" "$OLLAMA_SIF" ollama serve &
OLLAMA_PID=$!
READY=0
for i in {1..30}; do
  sleep 5
  if curl -s "http://localhost:${OLLAMA_PORT}/api/tags" > /dev/null; then READY=1; break; fi
  echo "[INFO] Still waiting ($i)..."
done
if [ "$READY" -ne 1 ]; then echo "[ERROR] Ollama failed to start."; kill $OLLAMA_PID; exit 1; fi
echo "[INFO] Ollama is ready."

module load miniconda3/24.1.2-py310
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate tabular-data

cd "${TABULAR_CODE_DIR}"
export OLLAMA_BASE_URL="http://localhost:${OLLAMA_PORT}"
export AGENT_LLM="QWEN3.8-27B"
export PIPELINE_LLM="QWEN3.8-27B"
export LOGS_FOLDER="${TABULAR_CODE_DIR}/logs/${JOB_TAG}"

WORK=".curate_agent_calibration/new2026_pk_summary_qwen38_${ARM_B_MODE}${WORK_TAG}"
echo "[INFO] Running the v2 cascade (Arm B mode = $ARM_B_MODE) on PMID $PMID..."
python scripts/run_cascade_benchmark.py --dataset "$DATASET" --pmid "$PMID" --work-dir "$WORK" --arm-b-mode "$ARM_B_MODE"
PY_EXIT_CODE=$?

echo "[INFO] Stopping Ollama server..."
kill $OLLAMA_PID; wait $OLLAMA_PID 2>/dev/null

echo "[INFO] Syncing logs, per-unit artifacts and summary to scratch: $SCRATCH_DEST"
mkdir -p "$SCRATCH_DEST"
SLURM_OUT_BASE="${SLURM_JOB_NAME}-${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}"
rsync -a "${TABULAR_CODE_DIR}/${SLURM_OUT_BASE}.out" "$SCRATCH_DEST/" 2>/dev/null
rsync -a "${TABULAR_CODE_DIR}/${SLURM_OUT_BASE}.err" "$SCRATCH_DEST/" 2>/dev/null
[ -d "$LOGS_FOLDER" ] && rsync -a "$LOGS_FOLDER/" "$SCRATCH_DEST/logs/"
[ -d "$WORK/cascade/$PMID" ] && rsync -a "$WORK/cascade/$PMID/" "$SCRATCH_DEST/cascade_${PMID}/"
[ -f "$WORK/cascade_summary_${PMID}.json" ] && rsync -a "$WORK/cascade_summary_${PMID}.json" "$SCRATCH_DEST/"

# the deliverable: the paper's combined cascade table, in collection naming, + its summary
COMBINED="$WORK/cascade/$PMID/pk_summary/combined.csv"
mkdir -p "$CURATED/$CURATED_SET" "$MIRROR/$CURATED_SET"
if [ -s "$COMBINED" ]; then
  cp "$COMBINED" "$CURATED/$CURATED_SET/${PMID}_cascade-qwen38.csv"
  echo "[INFO] curated table: $CURATED/$CURATED_SET/${PMID}_cascade-qwen38.csv ($(( $(wc -l < "$COMBINED") - 1 )) rows)"
else
  echo "[WARN] no combined.csv for $PMID"
fi
[ -f "$WORK/cascade_summary_${PMID}.json" ] && cp "$WORK/cascade_summary_${PMID}.json" "$CURATED/$CURATED_SET/"
rsync -a "$CURATED/$CURATED_SET/" "$MIRROR/$CURATED_SET/" && echo "[INFO] mirrored to $MIRROR/cascade_qwen38"

if [ "$PY_EXIT_CODE" -ne 0 ]; then echo "[ERROR] Python script failed with exit code $PY_EXIT_CODE"; exit $PY_EXIT_CODE; fi
echo "[INFO] PMID $PMID cascade completed successfully."

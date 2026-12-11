#!/usr/bin/env bash
# Downloads the SFT dataset from the Hugging Face Hub to $WORK_DIR/datasets/<name> and runs its restore_dataset.py to
# verify file SHA-256 checksums, extract media/part-*.tar into media/<sha256>.png, and validate all image references.
# A directory that already matches its record is left as it is.
#   WORK_DIR=<work dir> bash scripts/download_dataset.sh
#   DATASET_REPO=336labs/TurboRUA-Data DATASET_REVISION=main DATA_DIR=<dir> bash scripts/download_dataset.sh
set -euo pipefail

# the work directory, uv and the Hub's client are the installer's
# shellcheck source=install/common.sh
source "$(dirname "$0")/install/common.sh"

DATASET_REPO=${DATASET_REPO:-336labs/TurboRUA-Data}
DATASET_REVISION=${DATASET_REVISION:-main}
DATA_DIR=${DATA_DIR:-$WORK_DIR/datasets/${DATASET_REPO##*/}}
# the directory's record of what was fetched and restored
RECORD_NAME=.turborua_dataset

dataset_state() {
  echo "repository $DATASET_REPO"
  echo "revision $DATASET_REVISION"
  sha256sum "$DATA_DIR/SHA256SUMS" "$DATA_DIR/dataset.json" "$DATA_DIR/media_manifest.jsonl" | awk '{print $1}'
  find "$DATA_DIR/media" -maxdepth 1 -type f -name '*.png' | wc -l | tr -d ' '
}

if [ -f "$DATA_DIR/$RECORD_NAME" ] && [ -f "$DATA_DIR/SHA256SUMS" ] && [ -d "$DATA_DIR/media" ]; then
  if STATE_DIFFERENCE=$(diff "$DATA_DIR/$RECORD_NAME" <(dataset_state)); then
    exit 0
  fi
  echo "$DATA_DIR is not what its record states (<: the record, >: the directory) and is fetched anew:"
  echo "$STATE_DIFFERENCE"
fi

require_tools curl getent tar sha256sum
install_uv

echo "Downloading $DATASET_REPO ($DATASET_REVISION) to $DATA_DIR..."
download_from_hub dataset "$DATASET_REPO" "$DATASET_REVISION" "$DATA_DIR"

echo "Restoring and verifying images in $DATA_DIR..."
if [ -x "$WORK_DIR/envs/verl/bin/python" ]; then
  "$WORK_DIR/envs/verl/bin/python" "$DATA_DIR/restore_dataset.py" "$DATA_DIR"
else
  uv run --no-project --python "$VERL_PYTHON_VERSION" "$DATA_DIR/restore_dataset.py" "$DATA_DIR"
fi

dataset_state > "$DATA_DIR/$RECORD_NAME"
echo "Dataset ready at $DATA_DIR"

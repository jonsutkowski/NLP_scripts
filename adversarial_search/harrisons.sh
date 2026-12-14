#!/usr/bin/env bash
set -euo pipefail

# Define environment variables
NOTEBOOK_URL="https://notebook.google.com/notebook/b0436c6a-ac45-4e74-942e-7adcf90639ad"
WORKING_DIR="/home/jsutkowski/scripts/NLP_scripts/adversarial_search"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"

# Specify output path
mkdir -p "$WORKING_DIR/reports"
RESPONSE_MD="${WORKING_DIR}/reports/${TIMESTAMP}_report.md"

# Ensure WORKING_DIR and TIMESTAMP are set before this block
POSTULATES_FILE="${WORKING_DIR}/${TIMESTAMP}_postulates.txt"

if [[ $# -ge 1 ]]; then
  if [[ ! -f "$1" ]]; then
    echo "Error: postulates file not found: $1" >&2
    exit 1
  fi
  POSTULATES_FILE="$1"
else
  printf "Paste in your postulates, with each postulate separated by a blank line. Press Ctrl+D when finished.\n" >&2
  cat > "$POSTULATES_FILE"
  printf "\nCreated postulates file! Path: ${POSTULATES_FILE}\n\n"
fi

# Strip accidental \r (CRLF) from mobile SSH paste buffers
sed -i 's/\r$//' "$POSTULATES_FILE"

# Specify checkpoint file to use.
CHECKPOINT_FILE="${WORKING_DIR}/audit_checkpoint.jsonl"

echo python ${WORKING_DIR}/adversarial_search.py \
  --notebook $NOTEBOOK_URL \
  --output $RESPONSE_MD \
  --checkpoint $CHECKPOINT_FILE \
  --postulates "$POSTULATES_FILE"

# This calls some custom scripts which send me a text of the results when complete.
printf "sleeping 50. zzz\n\n"
sleep 50

source "$HOME/.bash_functions"
j.tgf "$RESPONSE_MD" "j.harr report (submitted ${TIMESTAMP})"


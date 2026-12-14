#!/usr/bin/env bash
set -euo pipefail

KEY_FILE="/home/jsutkowski/scripts/credentials/gemini_api_free_tier.txt"
GEMINI_MODEL="gemini-3.5-flash-lite"
OLLAMA_MODEL="biocauses"
OLLAMA_URL="http://localhost:11434/api/generate"

IS_ABBREVIATION=false
POSITIONAL_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --abbreviation)
      IS_ABBREVIATION=true
      shift
      ;;
    --)
      shift
      while [[ $# -gt 0 ]]; do
        POSITIONAL_ARGS+=("$1")
        shift
      done
      ;;
    *)
      POSITIONAL_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ ${#POSITIONAL_ARGS[@]} -lt 1 ]]; then
  echo "Usage: $0 [--abbreviation] <TERM_OR_ABBREVIATION> [optional context]" >&2
  exit 1
fi

for cmd in curl jq; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "Error: '$cmd' is required but not installed." >&2
    exit 1
  fi
done

TARGET="${POSITIONAL_ARGS[0]}"
if [[ ${#POSITIONAL_ARGS[@]} -gt 1 ]]; then
  CONTEXT="${POSITIONAL_ARGS[*]:1}"
else
  CONTEXT=""
fi

EXPANDED_TERM=""

if [[ "$IS_ABBREVIATION" == true ]]; then
  if [[ ! -r "$KEY_FILE" ]]; then
    echo "Error: Cannot read Gemini API key at $KEY_FILE" >&2
    exit 1
  fi

  API_KEY="$(tr -d '[:space:]' < "$KEY_FILE")"

  if [[ -n "$CONTEXT" ]]; then
    GEMINI_PROMPT="What does the abbreviation or acronym \"${TARGET}\" most likely refer to in biology, medicine, pathology, or bioinformatics (context: ${CONTEXT})? Reply with ONLY a single word or a very brief phrase (no punctuation, no explanation, no alternatives)."
  else
    GEMINI_PROMPT="What does the abbreviation or acronym \"${TARGET}\" most likely refer to in biology, medicine, pathology, or bioinformatics? Reply with ONLY a single word or a very brief phrase (no punctuation, no explanation, no alternatives)."
  fi

  GEMINI_PAYLOAD="$(jq -n --arg prompt "$GEMINI_PROMPT" '{
    contents: [
      {
        parts: [
          { text: $prompt }
        ]
      }
    ],
    generationConfig: {
      temperature: 0.1,
      maxOutputTokens: 32
    }
  }')"

  GEMINI_RESPONSE="$(curl -sS -f \
    -H "Content-Type: application/json" \
    -H "x-goog-api-key: ${API_KEY}" \
    -X POST \
    -d "$GEMINI_PAYLOAD" \
    "https://generativelanguage.googleapis.com/v1beta/models/${GEMINI_MODEL}:generateContent")"

  EXPANDED_TERM="$(printf '%s' "$GEMINI_RESPONSE" | jq -r '
    [.candidates[0].content.parts[]?.text // empty]
    | join(" ")
    | gsub("^\\s+|\\s+$"; "")
  ')"

  if [[ -z "$EXPANDED_TERM" ]]; then
    echo "Error: Gemini returned an empty expansion for '${TARGET}'." >&2
    exit 1
  fi

  if [[ -n "$CONTEXT" ]]; then
    OLLAMA_INPUT="\"${TARGET}\" (${EXPANDED_TERM}), ${CONTEXT}"
  else
    OLLAMA_INPUT="\"${TARGET}\" (${EXPANDED_TERM})"
  fi
  DOC_TITLE="${TARGET} (${EXPANDED_TERM})"
  printf "\nPer Gemini query, assuming '${TARGET}' means '${EXPANDED_TERM}'.\n"
  
else
  if [[ -n "$CONTEXT" ]]; then
    OLLAMA_INPUT="\"${TARGET}\", ${CONTEXT}"
  else
    OLLAMA_INPUT="\"${TARGET}\""
  fi
  DOC_TITLE="${TARGET}"
fi

OUT_DIR="/home/jsutkowski/scripts/NLP_scripts/four_causes/reports/"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
SAFE_TARGET="$(printf '%s' "$TARGET" | tr -cs '[:alnum:]_-' '_')"

mkdir -p "$OUT_DIR"
RESPONSE_MD="${OUT_DIR}/${TIMESTAMP}_${SAFE_TARGET}.md"
THINKING_MD="${OUT_DIR}/${TIMESTAMP}_${SAFE_TARGET}_thinking.md"

{
  printf '# %s\n\n' "$DOC_TITLE"
  [[ -n "$CONTEXT" ]] && printf '**Context:** %s\n\n' "$CONTEXT"
  printf '_Generated: %s | Model: %s_\n\n' "$(date -Iseconds)" "$OLLAMA_MODEL"
} > "$RESPONSE_MD"

{
  printf '# Thinking Trace: %s\n\n' "$DOC_TITLE"
  [[ -n "$CONTEXT" ]] && printf '**Context:** %s\n\n' "$CONTEXT"
  printf '_Generated: %s | Model: %s_\n\n' "$(date -Iseconds)" "$OLLAMA_MODEL"
} > "$THINKING_MD"

OLLAMA_PAYLOAD="$(jq -n \
  --arg model "$OLLAMA_MODEL" \
  --arg prompt "$OLLAMA_INPUT" \
  '{
    model: $model,
    prompt: $prompt,
    think: true,
    stream: true
  }')"

printf "\nRunning Ollama with the following parameters:"
printf "$OLLAMA_PAYLOAD\n"

curl -sS -N -f \
  -H "Content-Type: application/json" \
  -X POST \
  -d "$OLLAMA_PAYLOAD" \
  "$OLLAMA_URL" | while IFS= read -r line; do
  [[ -z "$line" ]] && continue

  # Print response tokens live to stdout and continuously append to report Markdown
  resp_chunk="$(printf '%s\n' "$line" | jq --unbuffered -j '.response // empty')"
  if [[ -n "$resp_chunk" ]]; then
    printf '%s' "$resp_chunk"
    printf '%s' "$resp_chunk" >> "$RESPONSE_MD"
  fi

  # Continuously append thinking tokens to thinking Markdown
  think_chunk="$(printf '%s\n' "$line" | jq --unbuffered -j '.thinking // empty')"
  if [[ -n "$think_chunk" ]]; then
    printf '%s' "$think_chunk" >> "$THINKING_MD"
  fi
done

printf '\n\n' >> "$RESPONSE_MD"
printf '\n\n' >> "$THINKING_MD"
printf '\n\nSaved report to: %s\nSaved thinking to: %s\n' "$RESPONSE_MD" "$THINKING_MD" >&2

# This calls some custom scripts which send me a text of the results when complete.
source "$HOME/.bash_functions"
j.tgf "$RESPONSE_MD" "j.fc: ${SAFE_TARGET}"
j.tgf "$THINKING_MD" "j.fc (thinking process): ${SAFE_TARGET}"

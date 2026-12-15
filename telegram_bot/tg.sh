#!/usr/bin/env bash
set -euo pipefail # Exit on errors (-e), unset variables (-u), and failed pipeline stages (-o pipefail).

# Allow overriding where the two .txt files live (defaults to current directory) # Section note explaining config directory behavior.
CFG_DIR="/home/jsutkowski/scripts/NLP_scripts/telegram_bot" # Set CFG_DIR (path to telegram alerts directory)
TOKEN_FILE="${CFG_DIR}/telegram_bot_api.txt" # Build the full path to the file holding the bot API token.
CHAT_ID_FILE="${CFG_DIR}/telegram_bot_chat_id.txt" # Build the full path to the file holding the target chat ID.

usage() { # Define a helper function to print usage info and exit when invoked with bad arguments.
  cat <<'EOF' # Print multi-line help text without expanding variables inside the block.
Usage: # Show command usage header.
  ./tg.sh updates # Show subcommand to fetch recent Telegram updates.
  ./tg.sh send "Your message text here" # Show subcommand to send a message passed as arguments.
  echo "Piped output" | ./tg.sh send # Show subcommand reading message text from standard input (stdin).
  ./tg.sh document /path/to/file.txt ["Optional caption"]

EOF
  exit 1 # Exit with status 1 to signal invalid usage or missing input.
} # Close the usage function definition.

[[ $# -ge 1 ]] || usage # Verify at least one argument was passed ($# >= 1); otherwise print usage and exit.

if [[ ! -r "$TOKEN_FILE" ]]; then # Check that TOKEN_FILE exists and is readable by the current user.
  echo "Error: cannot read $TOKEN_FILE" >&2 # Write a clear error message to standard error (fd 2).
  exit 1 # Exit with status 1 because the token cannot be read.
fi # End the token readability check.

BOT_TOKEN="$(tr -d '[:space:]' < "$TOKEN_FILE")" # Read TOKEN_FILE and strip all whitespace (newlines, spaces, tabs).
if [[ -z "$BOT_TOKEN" ]]; then # Check whether BOT_TOKEN ended up empty after stripping whitespace.
  echo "Error: $TOKEN_FILE is empty" >&2 # Report the empty token file to standard error.
  exit 1 # Exit with status 1 since no token is available.
fi # End the empty-token check.

CMD="$1" # Capture the first argument as the subcommand name (updates or send).
shift # Remove $1 from positional parameters so remaining args ($@) are subcommand arguments.

# Define function, "load_chat_id", which is only run when the script needs a chat ID to run.
load_chat_id() {
  if [[ ! -r "$CHAT_ID_FILE" ]]; then
    echo "Error: cannot read $CHAT_ID_FILE" >&2
    exit 1
  fi
  CHAT_ID="$(tr -d '[:space:]' < "$CHAT_ID_FILE")"
  if [[ -z "$CHAT_ID" ]]; then
    echo "Error: $CHAT_ID_FILE is empty" >&2
    exit 1
  fi
}


case "$CMD" in # Dispatch behavior based on the requested subcommand.
  updates) # Match the "updates" subcommand.
    curl -fsS "https://api.telegram.org/bot${BOT_TOKEN}/getUpdates" # Call Telegram's getUpdates API; fail silently on HTTP errors (-f), suppress progress (-s), show errors (-S).
    echo # Print a trailing newline because curl's JSON output usually omits one.
    ;; # End the "updates" branch.

  send) # Match the "send" subcommand.
    load_chat_id

    if [[ $# -gt 0 ]]; then # If extra arguments were passed after "send", use them as the message text.
      MSG="$*" # Join all remaining positional arguments into one string separated by the first char of IFS (space).
    elif [[ ! -t 0 ]]; then # Otherwise, if stdin (fd 0) is not a terminal (e.g., a pipe or redirect), read from it.
      MSG="$(cat)" # Read all data from stdin into MSG.
    else # Neither command-line text nor piped/redirected stdin was provided.
      echo "Error: provide message text as an argument or via stdin" >&2 # Explain how to supply message text to standard error.
      usage # Print usage instructions and exit with status 1.
    fi # End message source selection.

    if [[ -z "${MSG//[:space:]/}" ]]; then # Note: `//[:space:]/` matches literal chars `[:space:]` (not a character class); empty check is still safe for empty strings.
      echo "Error: message text is empty" >&2 # Report empty message text to standard error.
      exit 1 # Exit with status 1 rather than sending a blank message.
    fi # End empty-message check.

    curl -fsS -X POST "https://api.telegram.org/bot${BOT_TOKEN}/sendMessage" \
      --data-urlencode "chat_id=${CHAT_ID}" \
      --data-urlencode "text=${MSG}"
    echo # Print a trailing newline after Telegram's JSON response.
    ;; # End the "send" branch.

  # Below is the same idea but to send files, too.
  document)
    load_chat_id

    FILE_PATH="${1:-}"
    CAPTION="${2:-}"

    if [[ -z "$FILE_PATH" ]]; then
      echo "Error: provide a file path for document" >&2
      usage
    fi

    if [[ ! -r "$FILE_PATH" ]]; then
      echo "Error: cannot read file $FILE_PATH" >&2
      exit 1
    fi

    # Upload file via multipart/form-data to Telegram sendDocument
    if [[ -n "$CAPTION" ]]; then
      curl -fsS -X POST "https://api.telegram.org/bot${BOT_TOKEN}/sendDocument" \
        -F "chat_id=${CHAT_ID}" \
        -F "document=@${FILE_PATH}" \
        -F "caption=${CAPTION}"
    else
      curl -fsS -X POST "https://api.telegram.org/bot${BOT_TOKEN}/sendDocument" \
        -F "chat_id=${CHAT_ID}" \
        -F "document=@${FILE_PATH}"
    fi
    echo
    ;;

  *) # Match any unrecognized subcommand.
    usage # Display usage help and exit with status 1.
    ;; # End the fallback branch.
esac # Close the case statement.

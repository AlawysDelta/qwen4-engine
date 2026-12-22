#!/bin/sh
# Starts the Qwen 4 engine at http://127.0.0.1:9932/v1 . Ctrl+C saves the chats and stops it. It needs most of the card.
exec "$(dirname "$(readlink -f "$0")")/build/qwen4" "$@"

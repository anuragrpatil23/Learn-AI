#!/bin/sh
# Start the scanner (server.py) and open it in the browser. Any extra words go to server.py, e.g. --port 8131.
# DYLD_LIBRARY_PATH is cleared for the reason given in chat.sh.
cd "$(dirname "$0")/../.." || exit 1
PORT=8130; prev=; for w in "$@"; do [ "$prev" = --port ] && PORT=$w; prev=$w; done
URL="http://127.0.0.1:$PORT"
if curl -s -o /dev/null "$URL/api/labels"; then echo "Already running at $URL"; open "$URL"; exit 0; fi
if [ -z "$NO_OPEN" ]; then (until curl -s -o /dev/null "$URL/api/labels"; do sleep 0.5; done; open "$URL") & fi
exec env -u DYLD_LIBRARY_PATH .venv-chat/bin/python interp/app/server.py "$@"

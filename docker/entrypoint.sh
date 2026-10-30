#!/bin/bash
set -e

# The image installs with pip, not uv, so run the venv directly
KOKORODOKI=(/root/.venvs/kdvenv/bin/python3.12 /root/.local/bin/kdoki/src/main.py)

echo "Starting..."
echo "TTY: $(tty)"

if [ "$SKIP_STARTUP_MSG" != "1" ]; then
    # Without sound this fails; keep going so the error shows and the service starts
    "${KOKORODOKI[@]}" -t "Starting..." || true
fi

exec "${KOKORODOKI[@]}" "$@"

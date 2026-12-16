#!/bin/bash
set -e

# The image installs with pip, not uv, so run the venv directly
KOKORODOKI=(/root/.venvs/kdvenv/bin/python3.12 /root/.local/bin/kdoki/src/main.py)

echo "Starting..."
echo "TTY: $(tty)"

exec "${KOKORODOKI[@]}" "$@"

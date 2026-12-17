#!/usr/bin/env bash
# Print the CHANGELOG.md section of one version (the text under "## [X.Y.Z] - date")
set -euo pipefail

version="$1"
notes=$(awk -v ver="$version" '
  /^## \[/ { if (found) exit; if (index($0, "## [" ver "]") == 1) { found = 1; next } }
  /^\[[^]]+\]: / { if (found) exit }
  found { print }
' "${2:-CHANGELOG.md}")

if [ -z "${notes//[[:space:]]/}" ]; then
  echo "CHANGELOG.md has no section for $version" >&2
  exit 1
fi
printf '%s\n' "$notes" | sed -e '/./,$!d'

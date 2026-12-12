#!/usr/bin/env bash
# Build the final-submission ZIP: every project file git tracks or would track, plus the built
# database (data/asrs.duckdb, not committed), so the archive runs without the build steps.
set -euo pipefail
cd "$(dirname "$0")"
out=submission.zip
rm -f "$out"
{ git ls-files -co --exclude-standard; echo data/asrs.duckdb; } | grep -vx "$out" | zip -q "$out" -@
unzip -l "$out" | tail -n 1

#!/usr/bin/env bash
# Download and unzip the NHTSA ODI complaints flat file (public US government data)
# into data/raw/. Field descriptions: CMPL.txt on the same NHTSA page.
#
# NHTSA updates this file daily, so the checksum is NOT pinned (a pinned hash
# would fail tomorrow). Instead the script prints the download date, SHA256 and
# line count: copy them into docs/data_quality_log.md so results can be traced
# to the exact file they came from. Point-in-time views filter on LDATE.
set -euo pipefail

URL="https://static.nhtsa.gov/odi/ffdd/cmpl/FLAT_CMPL.zip"

if [[ -z "$URL" ]]; then
  echo "Fill in URL in $0 first." >&2
  exit 1
fi

dest_dir="$(cd "$(dirname "$0")/.." && pwd)/data/raw"
mkdir -p "$dest_dir"
dest="$dest_dir/$(basename "$URL")"
curl -sSfL "$URL" -o "$dest"
unzip -o -q "$dest" -d "$dest_dir"

txt="$dest_dir/FLAT_CMPL.txt"
echo "Downloaded: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "SHA256 (zip): $(sha256sum "$dest" | cut -d' ' -f1)"
echo "Lines (txt): $(wc -l < "$txt")"

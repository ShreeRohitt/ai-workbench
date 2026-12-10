#!/usr/bin/env bash
# Download the NHTSA ODI complaints flat file (public US government data).
# Checksum-pinned so every run uses exactly the same file.
#
# TODO (Rohit, 06-M1 step 1): find the complaints flat file and its field-description
# file on NHTSA's datasets page, then fill in URL and SHA256 below.
# Get the checksum after your first manual download:  sha256sum <file>
#
# Note: NHTSA updates this file over time. Pinning the checksum means a new upstream
# version fails loudly instead of silently changing your results.
set -euo pipefail

URL=""     # TODO
SHA256=""  # TODO

if [[ -z "$URL" || -z "$SHA256" ]]; then
  echo "Fill in URL and SHA256 in $0 first." >&2
  exit 1
fi

dest_dir="$(cd "$(dirname "$0")/.." && pwd)/data/raw"
mkdir -p "$dest_dir"
dest="$dest_dir/$(basename "$URL")"
curl -sSfL "$URL" -o "$dest"
echo "$SHA256  $dest" | sha256sum -c -

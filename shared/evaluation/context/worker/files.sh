#!/bin/sh
# Trusted framing: one base64 archive of regular files, then the submitted program.
set -eu
IFS= read -r archive
cd /work
printf '%s' "$archive" | base64 -d | tar -xf -
if [ -e /worker.lua ]; then
    exec lua5.4 /worker.lua
fi
exec bash --noprofile --norc -s

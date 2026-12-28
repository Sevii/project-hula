#!/bin/sh
set -eu
cd "$(dirname "$0")/../shared/evaluation/context/worker"
runtime="${1:-podman}"
case "$runtime" in podman|docker) ;; *) exit 2 ;; esac
for interface in bash lua sqlite; do
    "$runtime" build -f Containerfile --target "$interface" -t "localhost/hula-$interface:v1" .
done

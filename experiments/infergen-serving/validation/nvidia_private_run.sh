#!/usr/bin/env bash
# Both names use one acceptance procedure and the same evidence format.
exec bash "$(dirname -- "$0")/h20_private_run.sh" "$@"

#!/usr/bin/env bash
set -euo pipefail
if (( $# < 1 || $# > 2 )); then
    echo "Usage: bash build.sh USER_SUPPLIED_INFERGEN_GIT_CHECKOUT [LOCAL_IMAGE_TAG]" >&2
    exit 2
fi
source_dir=$(cd -- "$1" && pwd -P)
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
pin=0b5f4edb284b2190dfa48a65768ed8412591687e
tag=${2:-fl-infergen-minicpm5:hopper-local}
if [[ $(git -C "$source_dir" rev-parse --verify HEAD) != "$pin" ]]; then
    echo "Expected InferGen checkout at $pin; refusing to build." >&2
    exit 1
fi
echo 'Private local build only: contains user-supplied InferGen code; do not redistribute without permission.' >&2
# Stage only the immutable runtime package, never the checkout's working tree,
# .git, credentials, weights or unrelated project files.
umask 077
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
git --no-replace-objects -C "$source_dir" archive "$pin" infergen | tar -x -C "$stage"
cp -R "$here/adapter" "$stage/adapter"
cp "$here"/{Dockerfile,serve.py,model-lock.json,.dockerignore} "$stage/"
# mktemp keeps the stage private on the host; installed sources must also be
# readable when Docker uses a non-root runtime UID.
chmod -R a+rX "$stage/infergen" "$stage/adapter"
chmod a+r "$stage/serve.py" "$stage/model-lock.json"
docker build --platform=linux/amd64 --network=none --tag "$tag" "$stage"

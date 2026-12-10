#!/bin/sh
# The measurement adds host-side counters and reuses the checked indexed Metal archive.
set -eu
if [ "$#" -ne 2 ]; then
  echo 'Usage: build_m2_indexed_clock.sh NEW_BUILD_DIRECTORY EXISTING_INDEXED_BUILD' >&2
  exit 2
fi
root=$(git rev-parse --show-toplevel)
indexed=$(cd "$2" && pwd)
mkdir "$1"
stage=$(cd "$1" && pwd)
mkdir "$stage/source"
git -C "$root" archive -o "$stage/source.tar" HEAD native/nanoattention scripts/experiments
tar -xf "$stage/source.tar" -C "$stage/source"
rm "$stage/source.tar"
cd "$stage/source"
for patch_name in m2max_indexed_gate.patch m2max_indexed_clock.patch; do
  patch -p1 -i "scripts/experiments/$patch_name"
done
ln -s "$indexed/fusion" "$stage/fusion"
ln -s "$indexed/bundle" "$stage/bundle"
cd native/nanoattention
zig build nano -Doptimize=ReleaseFast \
  "-Dinferd-core=$indexed/fusion/release/libnano_inferd_core.a" \
  --prefix "$stage/native" --summary all

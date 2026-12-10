#!/bin/sh
# Build the measurement-only indirect expert grid on the Qwen4 M2 Max archive.
set -eu
if [ "$#" -ne 2 ]; then
  echo 'Usage: build_m2_routed_grid.sh NEW_BUILD_DIRECTORY REFERENCE_BUILD' >&2
  exit 2
fi
root=$(git rev-parse --show-toplevel)
reference=$(cd "$2" && pwd)
mkdir "$1"
stage=$(cd "$1" && pwd)
mkdir "$stage/source"
git -C "$root" archive -o "$stage/source.tar" HEAD native/nanoattention scripts
tar -xf "$stage/source.tar" -C "$stage/source"
rm "$stage/source.tar"
cd "$stage/source"
for part in m2max_indexed_gate m2max_indexed_clock m2max_routed_grid; do
  patch -p1 -i "scripts/experiments/$part.patch"
done
ln -s "$reference/fusion" "$stage/fusion"
cd native/nanoattention
zig build nano -Doptimize=ReleaseFast \
  "-Dinferd-core=$reference/fusion/release/libnano_inferd_core.a" \
  --prefix "$stage/native" --summary all
cd "$root"
EVONINFER_BUILD="$stage" uv run --locked --extra inference python \
  "$stage/source/scripts/compile_qwen4_m2max.py" --weights embedded --output "$stage/bundle"

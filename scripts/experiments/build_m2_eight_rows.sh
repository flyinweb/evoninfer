#!/bin/sh
# Build the experiment from a committed revision and the reference fusion library.
set -eu
if [ "$#" -ne 2 ] && [ "$#" -ne 3 ]; then
  echo 'Usage: build_m2_eight_rows.sh NEW_BUILD_DIRECTORY REFERENCE_BUILD [GATE_PATCH_FILENAME]' >&2
  exit 2
fi
root=$(git rev-parse --show-toplevel)
mkdir "$1"
stage=$(cd "$1" && pwd)
reference=$(cd "$2" && pwd)
mkdir "$stage/source"
git -C "$root" archive -o "$stage/source.tar" HEAD native/nanoattention scripts
tar -xf "$stage/source.tar" -C "$stage/source"
rm "$stage/source.tar"
cd "$stage/source"
patch -p1 -i scripts/experiments/m2max_eight_rows.patch
if [ "$#" -eq 3 ]; then
  patch -p1 -i "scripts/experiments/$3"
fi
ln -s "$reference/fusion" "$stage/fusion"
cd native/nanoattention
zig build nano -Doptimize=ReleaseFast \
  "-Dinferd-core=$reference/fusion/release/libnano_inferd_core.a" \
  --prefix "$stage/native" --summary all
cd "$root"
EVONINFER_BUILD="$stage" uv run --locked --extra inference python \
  "$stage/source/scripts/compile_qwen4_m2max.py" --weights embedded \
  --capture "$stage/source/scripts/experiments/m2max_eight_pipelines.txt" \
  --output "$stage/bundle"

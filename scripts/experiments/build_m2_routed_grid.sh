#!/bin/sh
# Build a measured Q4 expert dispatch policy on the M2 Max archive.
set -eu
if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
  echo 'Usage: build_m2_routed_grid.sh NEW_BUILD_DIRECTORY REFERENCE_BUILD [routed-grid|joined-down|static-shared|shared-four]' >&2
  exit 2
fi
case "${3-routed-grid}" in
  routed-grid) policy=m2max_routed_grid ;;
  joined-down) policy=m2max_joined_down ;;
  static-shared) policy=m2max_static_shared ;;
  shared-four) policy=m2max_shared_four ;;
  *) exit 2 ;;
esac
root=$(git rev-parse --show-toplevel)
reference=$(cd "$2" && pwd)
mkdir "$1"
stage=$(cd "$1" && pwd)
mkdir "$stage/source"
git -C "$root" archive -o "$stage/source.tar" HEAD native/nanoattention scripts
tar -xf "$stage/source.tar" -C "$stage/source"
rm "$stage/source.tar"
cd "$stage/source"
for part in m2max_indexed_gate m2max_indexed_clock "$policy"; do
  patch -p1 -i "scripts/experiments/$part.patch"
done
ln -s "$reference/fusion" "$stage/fusion"
cd native/nanoattention
zig build nano -Doptimize=ReleaseFast \
  "-Dinferd-core=$reference/fusion/release/libnano_inferd_core.a" \
  --prefix "$stage/native" --summary all
cd "$root"
set --
case "$policy" in
  m2max_joined_down) set -- --capture "$stage/source/scripts/experiments/m2max_joined_pipelines.txt" ;;
  m2max_shared_four) set -- --capture "$stage/source/scripts/experiments/m2max_four_pipelines.txt" ;;
  m2max_static_shared) set -- --capture "$stage/source/scripts/experiments/m2max_static_pipelines.txt" ;;
esac
EVONINFER_BUILD="$stage" uv run --locked --extra inference python \
  "$stage/source/scripts/compile_qwen4_m2max.py" --weights embedded "$@" --output "$stage/bundle"

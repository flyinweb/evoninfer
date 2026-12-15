#!/bin/bash
# Produce every app and web size from the same unpadded, transparent artwork.
set -euo pipefail
cd "$(dirname "$0")/.."
artwork=desktop/evonwork.png
icons=desktop/src-tauri/icons
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
iconset="$work/EvonWork.iconset"
mkdir "$iconset"
for size in 16 32 128 256 512; do
    for scale in 1 2; do
        suffix=""
        if [[ "$scale" == 2 ]]; then suffix="@2x"; fi
        /usr/bin/sips -Z "$((size * scale))" "$artwork" --out \
            "$iconset/icon_${size}x${size}$suffix.png" >/dev/null
    done
done
/usr/bin/iconutil -c icns "$iconset" -o "$icons/icon.icns"
cp "$iconset/icon_512x512.png" "$icons/icon.png"
cp "$iconset/icon_128x128.png" src/evoninfer/static/brand.png
cp "$iconset/icon_128x128.png" website/public/assets/evonwork.png

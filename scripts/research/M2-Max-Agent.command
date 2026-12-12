#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
app=${EVONWORK_APP:-/Applications/EvonWork.app}
if [ ! -d "$app" ] && [ -z "${EVONWORK_APP:-}" ]; then app="$HOME/Applications/EvonWork.app"; fi
python="$app/Contents/Resources/local-engine/python/bin/python3.12"
if [ ! -x "$python" ]; then
  echo 'Install EvonWork or set EVONWORK_APP to its app bundle.' >&2
  exit 2
fi
exec "$python" -I -B "$root/run_frozen_agent.py" "$@"

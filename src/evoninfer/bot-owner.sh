#!/bin/sh
# The Studio host owns the only writer to our stdin. Reap the Harness and its
# local process group even when that host exits without running Python cleanup.
leader=$$
exec 3<&0
"$@" </dev/null 3<&- &
runtime=$!
(IFS= read -r unused <&3 || kill -TERM "-$leader" 2>/dev/null) </dev/null &
watcher=$!
exec 3<&-
trap 'kill -TERM "$runtime" 2>/dev/null || :' HUP INT TERM
wait "$runtime"
status=$?
kill -TERM "$watcher" 2>/dev/null || :
wait "$runtime" 2>/dev/null
wait "$watcher" 2>/dev/null
exit "$status"

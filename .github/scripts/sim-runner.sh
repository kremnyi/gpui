#!/bin/bash
# Runs one test binary in a booted iOS simulator, for cargo nextest.
bin=$1; shift
state=${RUNNER_TEMP:-/tmp}/sim; device=$state.device
until [ -s "$device" ]; do
  if mkdir "$state.lock" 2>/dev/null; then
    id=$(xcrun simctl list devices available | grep -E 'iPhone' | grep -oE '[0-9A-F-]{36}' | tail -1)
    { xcrun simctl boot "$id"; xcrun simctl bootstatus "$id" -b; } >&2
    echo "$id" > "$device"
  else sleep 2; fi
done
if [[ $(basename "$bin") != gpui_platform_ios-* && " $* " == *" --list "* ]]; then
  [[ " $* " == *" --ignored "* ]] || echo "$(basename "$bin" | sed 's/-[0-9a-f]*$//')_main: test"
  exit 0
fi
[[ $(basename "$bin") == gpui_platform_ios-* ]] || set --
export SIMCTL_CHILD_RUST_BACKTRACE=1
exec xcrun simctl spawn "$(cat "$device")" "$bin" "$@"

#!/usr/bin/env bash
# Draw the ten dialog geometries with EEGLAB (MATLAB) and with EEGPrep (Python) on Linux, then compare.
#
#   tools/gui_geometry/run_linux.sh <eeglab checkout> <output folder>
#
# Run from the EEGPrep checkout to test, with its Python environment active. Without DISPLAY, a private
# Xvfb display with the xfwm4 window manager is started for the run. Both checkouts are compared with
# origin/develop first: a checkout that was not pulled gives captures of old code.
set -euo pipefail

eeglab=$(cd "$1" && pwd)
out=$(mkdir -p "$2" && cd "$2" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
eegprep=$(cd "$here/../.." && pwd)

for repo in "$eeglab" "$eegprep"; do
    git -C "$repo" fetch --quiet origin
    echo "$repo: $(git -C "$repo" rev-parse HEAD), $(git -C "$repo" rev-list --count HEAD..origin/develop) commits behind origin/develop"
done | tee "$out/revisions.txt"

if [ -z "${DISPLAY:-}" ]; then
    private=$(mktemp -d)
    export DISPLAY=:$((200 + RANDOM % 200)) XAUTHORITY="$private/Xauthority"
    touch "$XAUTHORITY"
    xauth add "$DISPLAY" . "$(od -An -N16 -tx1 /dev/urandom | tr -d ' \n')"
    Xvfb "$DISPLAY" -screen 0 2560x1600x24 -dpi 96 -nolisten tcp -auth "$XAUTHORITY" &
    xvfb=$!
    sleep 2
    xfwm4 --compositor=off --sm-client-disable &
    trap 'kill $! $xvfb 2>/dev/null; rm -rf "$private"' EXIT
    sleep 2
fi

mkdir -p "$out/matlab" "$out/python"
matlab -nosplash -nodesktop -r "try, addpath('$eeglab/functions/guifunc', '$eeglab/functions/adminfunc', '$eeglab/functions/sigprocfunc', '$eeglab/functions/miscfunc', '$here/matlab'); cases = dir('$here/cases/*.json'); for iCase = 1:length(cases), draw_geometry(fullfile(cases(iCase).folder, cases(iCase).name), fullfile('$out/matlab', cases(iCase).name(1:end-5))); end, catch err, disp(getReport(err)); exit(1); end, exit(0);"
for casefile in "$here"/cases/*.json; do
    QT_QPA_PLATFORM=xcb PYTHONPATH="$eegprep/src" python "$here/draw_geometry.py" "$casefile" "$out/python/$(basename "$casefile" .json)"
done
python "$here/compare_positions.py" "$out/matlab" "$out/python" | tee "$out/positions.txt"
python "$here/pair_images.py" "$out/matlab" "$out/python" "$out/pairs"
echo "Pairs for the vision model (rules in $here/vision_rules.md): $out/pairs"

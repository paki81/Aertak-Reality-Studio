#!/usr/bin/env bash
root=$(dirname "$(readlink -f "$0")")
cd "$root" || exit 1
python=$root/runtime/python/bin/python3
[ -x "$python" ] || { echo "Aertak is not installed in this folder: run ./install.sh" >&2; exit 1; }
export PYTHONPATH=$root/src PYTHONNOUSERSITE=1     # Not the user's own packages in ~/.local.
exec "$python" -m aertak.studio "$@"

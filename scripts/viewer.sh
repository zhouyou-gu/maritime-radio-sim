#!/usr/bin/env bash
# Serve the local simulation and its viewer until Ctrl-C.
set -eu
cd "$(dirname "$0")/.."
case "${1:-step7_sea_buoy_ship}" in
    network) view="network.html" ;;
    *) view="?step=${1:-step7_sea_buoy_ship}" ;;
esac
echo "Open http://127.0.0.1:8766/viewer/$view"
exec python -m http.server 8766 --bind 127.0.0.1

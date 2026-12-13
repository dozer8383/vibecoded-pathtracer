#!/usr/bin/env bash
# Configure + build the core library, viewer and Python module.
# usage: ./build.sh [python-executable]   (default: /usr/bin/python3, which has numpy + nanobind)
set -euo pipefail
cd "$(dirname "$0")"
PY="${1:-/usr/bin/python3}"
if [ ! -f external/optix/include/optix.h ]; then
  git clone --depth 1 --branch v9.1.0 https://github.com/NVIDIA/optix-dev external/optix
fi
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$PY"
ninja -C build
echo
echo "Built. Use it with:"
echo "  export PYTHONPATH=$(pwd)/python"
echo "  $PY examples/01_quickstart.py"

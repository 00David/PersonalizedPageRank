#!/usr/bin/env bash
# Set up the Python virtual environment, then run every experiment (main_experiments.py).
#
# Usage: ./run_experiments.sh [input_file] [options of main_experiments.py]
#   With no argument, runs on 'data/dblp-undirected.txt' with the default options.
#   Example: ./run_experiments.sh data/dblp-undirected.txt --tp-probability 0.1 --power-iteration-n-runs 5 --push-m-runs 20
#
# With uv installed: environment managed by uv (uv.lock). Otherwise: .venv created with venv and pip
# (requirements.txt), which needs Python >= 3.14.

set -euo pipefail

# Paths relative to the project root, wherever the script is called from
cd "$(dirname "$0")"

if [[ $# -eq 0 ]]; then
	set -- data/dblp-undirected.txt
fi

if command -v uv > /dev/null; then
	echo "Setting up the environment with uv..."
	uv sync
	uv run main.py "$@"
	exit
fi

echo "uv not found: setting up the environment with venv and pip..."

# First Python >= 3.14 found
PYTHON=""
for candidate in python3.14 python3 python; do
	if command -v "$candidate" > /dev/null \
		&& "$candidate" -c "import sys; sys.exit(sys.version_info < (3, 14))" 2> /dev/null; then
		PYTHON="$candidate"
		break
	fi
done
if [[ -z "$PYTHON" ]]; then
	echo "Error: Python >= 3.14 is required (or install uv: https://docs.astral.sh/uv/)." >&2
	exit 1
fi

if [[ ! -x .venv/bin/python ]]; then
	"$PYTHON" -m venv .venv
fi
# A .venv created by uv has no pip
.venv/bin/python -m pip --version > /dev/null 2>&1 || .venv/bin/python -m ensurepip --upgrade
.venv/bin/python -m pip install --quiet -r requirements.txt

.venv/bin/python main.py "$@"

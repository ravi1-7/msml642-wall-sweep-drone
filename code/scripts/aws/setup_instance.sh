#!/bin/bash
# Prepare a fresh Ubuntu 24.04 (x86_64) cloud machine to run the wall-sweep experiments.
#
#   bash setup_instance.sh <git ref>        e.g. bash setup_instance.sh v1.0
#
# Installs build tools and uv, clones the repository at <git ref> into ~/wallsweep,
# installs the locked Python packages, and runs the smoke test. Safe to run twice.
set -euo pipefail

REF="${1:?usage: setup_instance.sh <git ref (tag, branch or commit)>}"
REPO="${REPO:-https://github.com/ravi1-7/msml642-wall-sweep-drone.git}"

sudo apt-get update -qq
# python3-dev: PyBullet is compiled from source and needs Python.h
sudo apt-get install -y -qq build-essential python3-dev git unzip awscli >/dev/null || \
    sudo apt-get install -y -qq build-essential python3-dev git unzip >/dev/null
command -v aws >/dev/null || sudo snap install aws-cli --classic
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

if [ ! -d "$HOME/wallsweep" ]; then
    git clone --quiet "$REPO" "$HOME/wallsweep"
fi
cd "$HOME/wallsweep"
git fetch --quiet --tags origin
git checkout --quiet "$REF"
cd code
uv sync --locked
uv run python scripts/smoke_test.py
echo "ready: $(git rev-parse HEAD) on $(nproc) CPUs ($(uname -m))"

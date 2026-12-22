#!/bin/sh
# Install the `taraz` command for the current user.
# --no-build-isolation: build with the setuptools already on the
# machine, so installation needs no network access.
set -e
cd "$(dirname "$0")"
python3 -m pip install --no-build-isolation --user .
echo "installed: taraz --version"

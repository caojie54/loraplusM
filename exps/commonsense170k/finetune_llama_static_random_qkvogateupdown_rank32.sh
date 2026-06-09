#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
METHOD=static_random RUN_NAME=llama-3-1-8b-static-random-qkvogateupdown-rank32-commonsense170k bash task.sh


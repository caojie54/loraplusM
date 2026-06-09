#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
METHOD=lora RUN_NAME=llama-3-1-8b-lora-qkvogateupdown-rank32-commonsense170k bash task.sh


#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

for METHOD_NAME in lora static_random dynamic_random; do
  METHOD="${METHOD_NAME}" RUN_NAME="llama-3-1-8b-${METHOD_NAME}-qkvogateupdown-rank${RANK:-32}-commonsense170k" bash task.sh
done


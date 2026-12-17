#!/usr/bin/env bash
# Machine 2: bash scripts/train_b1_g1.sh exp01
# Eval only: bash scripts/train_b1_g1.sh eval exp01
exec bash "$(dirname "$0")/train_b1.sh" --g1 "$@"

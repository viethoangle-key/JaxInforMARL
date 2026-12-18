#!/usr/bin/env bash
# Slower machine. Compare with v253 at the same training budget.
exec bash "$(dirname "$0")/train.sh" b1-g1-g2 "${1:-exp4m}" 976

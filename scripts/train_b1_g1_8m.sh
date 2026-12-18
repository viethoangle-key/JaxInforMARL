#!/usr/bin/env bash
# Faster machine. Pass a new tag for each repeat.
exec bash "$(dirname "$0")/train.sh" b1-g1 "${1:-exp8m}" 1952

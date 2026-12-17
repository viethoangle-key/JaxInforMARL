#!/usr/bin/env bash
# Machine 2: bash scripts/train_b1_g1.sh exp01
# Eval only: bash scripts/train_b1_g1.sh eval exp01
# Activate the local GPU environment.
source "$HOME/.virtualenvs/jaxinformarl/bin/activate"
unset LD_LIBRARY_PATH
export JAX_PLATFORMS=cuda,cpu MPLBACKEND=Agg

exec bash "$(dirname "$0")/train_b1.sh" --g1 "$@"

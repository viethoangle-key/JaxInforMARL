#!/usr/bin/env bash
VER_ARTIFACT=$1

python3 algorithm/visualize_coverage.py --wandb-artifact newitch123-lab/JaxInforMARL/PPO_RNN_Runner_State:v${VER_ARTIFACT} --coverage-arena 0.05 0.05 --coverage-max-steps 25 --coverage-cell-resolution 0.01 --coverage-robot-radius 0.001 --static-obs --output output/gifs/v${VER_ARTIFACT}_coverage-rl-nano.gif > output/logs/v${VER_ARTIFACT}_log-nano.txt

python3 algorithm/visualize_coverage.py --wandb-artifact newitch123-lab/JaxInforMARL/PPO_RNN_Runner_State:v${VER_ARTIFACT} --coverage-arena 0.25 0.25 --coverage-max-steps 100 --coverage-cell-resolution 0.05 --coverage-robot-radius 0.005 --static-obs --output output/gifs/v${VER_ARTIFACT}_coverage-rl-mini.gif > output/logs/v${VER_ARTIFACT}_log-mini.txt

python3 algorithm/visualize_coverage.py --wandb-artifact newitch123-lab/JaxInforMARL/PPO_RNN_Runner_State:v${VER_ARTIFACT} --coverage-arena 0.5 0.5 --coverage-max-steps 100 --coverage-cell-resolution 0.1 --coverage-robot-radius 0.01 --static-obs --output output/gifs/v${VER_ARTIFACT}_coverage-rl-small.gif > output/logs/v${VER_ARTIFACT}_log-small.txt

python3 algorithm/visualize_coverage.py --wandb-artifact newitch123-lab/JaxInforMARL/PPO_RNN_Runner_State:v${VER_ARTIFACT} --coverage-arena 5.4 6.0 --coverage-max-steps 2000 --coverage-cell-resolution 0.8 --static-obs --output output/gifs/v${VER_ARTIFACT}_coverage-rl-large.gif > output/logs/v${VER_ARTIFACT}_log-large.txt
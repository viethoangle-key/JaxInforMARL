#!/bin/bash
# A4
# for n in 4 8 16 32; do
#     bash scripts/eval.sh benchmark 283 --exp-name g2 --eval-a4 "$n"
# done

# A5
# for k in 0.5 0.9; do
#     bash scripts/eval.sh benchmark 283 --exp-name g2 --eval-a5 "$k"
# done

# A6
# bash scripts/eval.sh benchmark 283 --exp-name g2 --eval-a6

G3=294
G35=305

# G3
bash scripts/eval.sh benchmark "$G3" --exp-name g3 --trace
bash scripts/eval.sh benchmark "$G3" --exp-name g3 --eval-a2
bash scripts/eval.sh benchmark "$G3" --exp-name g3 --eval-a4 4

# G3 + G5
bash scripts/eval.sh benchmark "$G35" --exp-name g3-g5 --trace
bash scripts/eval.sh benchmark "$G35" --exp-name g3-g5 --eval-a2
bash scripts/eval.sh benchmark "$G35" --exp-name g3-g5 --eval-a4 4

# Compare against G2
bash scripts/eval.sh compare \
    283 283-a2 283-a4-4 \
    "$G3" "$G3-a2" "$G3-a4-4" \
    "$G35" "$G35-a2" "$G35-a4-4"
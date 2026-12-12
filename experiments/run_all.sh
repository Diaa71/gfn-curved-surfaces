#!/bin/bash
# the 36 runs of the study: three samplers and three seeds on the ellipse, on flower A, on flower B continued
# from A, and on flower B from the untrained state of the A run (the restart control)
set -e
cd "$(dirname "$0")"
for sampler in P C Clocal; do
    for seed in 301 302 303; do
        ./run.sh ellipse $sampler $seed
        ./run.sh A $sampler $seed
        ./run.sh B $sampler $seed
        START=runs/A/$sampler/seed$seed/ckpts/0000000.ckpt OUT=restart_control ./run.sh B $sampler $seed
    done
done

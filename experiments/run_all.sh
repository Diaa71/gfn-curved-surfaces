#!/bin/bash
# the 72 runs of the study, three samplers and three seeds each. on the curves: the ellipse, flower A, flower B
# continued from A, and flower B from the untrained state of the A run (the restart control). on the torus: patches
# A, the whole surface (U) from the untrained state of the A run, B continued from A, and the restart control
set -e
cd "$(dirname "$0")"
for sampler in P C Clocal; do
    for seed in 301 302 303; do
        ./run.sh ellipse $sampler $seed
        ./run.sh A $sampler $seed
        ./run.sh B $sampler $seed
        START=runs/A/$sampler/seed$seed/ckpts/0000000.ckpt OUT=restart_control ./run.sh B $sampler $seed

        ./run.sh torusA $sampler $seed
        untrained=runs/torusA/$sampler/seed$seed/ckpts/0000000.ckpt
        START=$untrained ./run.sh torusU $sampler $seed
        ./run.sh torusB $sampler $seed
        START=$untrained OUT=restart_control ./run.sh torusB $sampler $seed
    done
done

#!/bin/bash
# Trains the four samplers on one curve.
# usage: ./train.sh flower 5 0     (shape, level, seed)
shape=$1
level=$2
seed=$3
export PYTHONPATH=.
export OMP_NUM_THREADS=1

out=runs/$shape$level

# same network, number of steps and batch size (100 trajectories) for every sampler
common="seed=$seed evaluator.period=-1 n_samples=0 \
 policy.forward.n_hid=256 policy.forward.n_layers=3 \
 gflownet.optimizer.n_train_steps=10000 gflownet.optimizer.lr_z_mult=100 gflownet.random_action_prob=0.1"

torus="env=ctorus env.n_dim=1 env.length_traj=5 env.n_comp=5 env.vonmises_min_concentration=4 env.policy_encoding_dim_per_angle=10 \
 gflownet.optimizer.batch_size.forward=100"

# in the box, half of each batch goes backward from a grid of end points,
# otherwise the sampler collapses onto one or two bumps of the score
cube="env=ccube env.n_comp=5 buffer.train.type=grid buffer.train.n=10000 \
 gflownet.optimizer.batch_size.forward=50 gflownet.optimizer.batch_size.backward_dataset=50"

oncurve="proxy._target_=curves.OnCurve +proxy.shape=$shape +proxy.level=$level"
nearcurve="proxy._target_=curves.NearCurve +proxy.shape=$shape +proxy.level=$level proxy.reward_min=1e-4 proxy.do_clip_rewards=True"

# construction: sample the angle, with and without the stretching factor
python lib/gflownet/train.py $torus $oncurve $common hydra.run.dir=$out/construction/seed$seed &
python lib/gflownet/train.py $torus $oncurve +proxy.stretch=False $common hydra.run.dir=$out/construction_nostretch/seed$seed &

# correction: sample in the box, score the sample itself or its projection
python lib/gflownet/train.py $cube $nearcurve $common hydra.run.dir=$out/correction/seed$seed &
python lib/gflownet/train.py $cube $nearcurve +proxy.score_projected=True $common hydra.run.dir=$out/correction_projected/seed$seed &
wait

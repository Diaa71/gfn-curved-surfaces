#!/bin/bash
# one training run: ./run.sh <ellipse|A|B|torusU|torusA|torusB> <P|C|Clocal> <seed>
# ellipse, A and B are the curves (A and B on the flower). torusU is the whole torus, torusA and torusB its patches
#   OUT      folder of the runs (default runs). the run is written to OUT/<stage>/<sampler>/seed<seed>
#   START    saved state the run starts from: its weights, optimizer and log Z.
#            a B run starts from the last state of the A run of the same sampler and seed in OUT
#   RESUME   True continues the stopped run of this folder from START, which must be its last saved state
#   AGENT    agent class (default replay.GFlowNetAgent)
#   MARKS, UPDATES   another budget
usage() { echo "usage: ./run.sh <ellipse|A|B|torusU|torusA|torusB> <P|C|Clocal> <seed>" >&2; exit 1; }
[ $# = 3 ] || usage
stage=$1; sampler=$2; seed=$3
cd "$(dirname "$0")" || exit 1
out=${OUT:-runs}
dir=$out/$stage/$sampler/seed$seed
start=$START

case $stage in
    ellipse | torusU) scenario=whole; marks="[0,750000,1500000,3000000]"; updates=40000 ;;
    A | B | torusA | torusB) scenario=${stage#torus}; marks="[0,500000,1000000,2000000]"; updates=26666 ;;
    *) usage ;;
esac
# the curves have one angle in a box of two dimensions, the torus two angles in a box of three
case $stage in
    ellipse) shape=ellipse; module=curve; n_angles=1 ;;
    A | B) shape=flower; module=curve; n_angles=1 ;;
    *) shape=torus; module=torus; n_angles=2 ;;
esac
angles="env=ctorus env.n_dim=$n_angles env.length_traj=5 env.n_comp=5 env.vonmises_min_concentration=4 env.policy_encoding_dim_per_angle=10"
case $sampler in
    P) env="env=ccube env.n_dim=$((n_angles + 1)) env.n_comp=5" ;;
    C) env="$angles env._target_=curve.Angles" ;;
    Clocal) env="$angles env._target_=$module.Local +env.shape=$shape" ;;
    *) usage ;;
esac

[ "$scenario" = B ] && [ -z "$start" ] && start=$out/${stage%B}A/$sampler/seed$seed/ckpts/2000000.ckpt
if [ -n "$start" ]; then
    [ -f "$start" ] || { echo "run.sh: there is no saved state at $start" >&2; exit 1; }
    start="'$(realpath "$start")'"
fi
if [ "$RESUME" = True ]; then
    [ -n "$start" ] || { echo "run.sh: RESUME=True needs START, the last saved state of the run" >&2; exit 1; }
    # the configuration the run was started with stays in .hydra
    resume="+resume=True hydra.output_subdir=.hydra_resume"
elif [ -e "$dir/ckpts" ]; then
    echo "run.sh: $dir already holds a run. use another OUT, or RESUME=True with START" >&2; exit 1
fi

agent=${AGENT:-replay.GFlowNetAgent}
search_args=()
if [ "$agent" = local_search.GFlowNetAgent ]; then
    search_args=("+gflownet.search_depth=${SEARCH_DEPTH:-1}" "+gflownet.search_refinements=${SEARCH_REFINEMENTS:-1}" "+gflownet.search_anchors=${SEARCH_ANCHORS:-1}")
fi

export OMP_NUM_THREADS=1
python train.py $env float_precision=64 proxy._target_=$module.Reward +proxy.shape=$shape +proxy.scenario=$scenario \
    proxy.reward_function=exponential +proxy.reward_function_kwargs.beta=1 +proxy.reward_function_kwargs.alpha=1 \
    "gflownet._target_=$agent" "${search_args[@]}" seed=$seed gflownet.seed=$seed \
    evaluator.period=-1 n_samples=0 policy.forward.n_hid=256 policy.forward.n_layers=3 \
    gflownet.optimizer.z_dim=1 gflownet.optimizer.lr_z_mult=100 gflownet.random_action_prob=0.1 \
    "+start=${start:-null}" ${resume:-+resume=False} "+marks=${MARKS:-$marks}" +updates=${UPDATES:-$updates} \
    "hydra.run.dir='$dir'"

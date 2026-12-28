#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# MiniMax-H3 GRPO on 8 H100s: the one entry point of this recipe (README.md).
#
#   run.sh plan   [gate|rr|stock]            print the pins, paths and commands; changes nothing
#   run.sh fetch                             RL-Kernel at the locked commit, source tree checked
#   run.sh setup                             Python env, model, reward weights and prompts (~300 GB)
#   run.sh gate|rr|stock [hydra overrides]   one run on this node (NNODES=2: start it on both nodes)
#   run.sh slurm  gate|rr|stock [sbatch options]   the measured 2 x 4 layout under Slurm
#   run.sh verify <run directory>            acceptance check, independent of the training code
#
# H3_E2E_ROOT is the workspace: storage that every node sees. RL_KERNEL_DIR moves the RL-Kernel checkout.
# Everything RL-Kernel's scripts read (STEPS, CONTAINER, ACTOR_TP/CP/DP, RUN_TAG, ...) passes through.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)

usage() { sed -n '3,13p' "$0" | cut -c3-; exit 2; }
die() { echo "error: $*" >&2; exit 1; }
pin() { # dotted key in sources.lock.json
  python3 -c 'import json, sys
value = json.load(open(sys.argv[1]))
for key in sys.argv[2].split("."):
    value = value[key]
print(value)' "$HERE/sources.lock.json" "$1"
}
variant() { [[ ${1:-} =~ ^(gate|rr|stock)$ ]] || usage; }

action=${1:-}
[[ $action =~ ^(plan|fetch|setup|gate|rr|stock|slurm|verify)$ ]] || usage
shift
[[ $action == verify ]] && exec python3 "$HERE/verify.py" "$@"

: "${H3_E2E_ROOT:?set H3_E2E_ROOT to a workspace with 300 GB free that every node can see}"
[[ $H3_E2E_ROOT == /* ]] || die "H3_E2E_ROOT must be an absolute path"
RL_KERNEL_DIR=${RL_KERNEL_DIR:-$H3_E2E_ROOT/src/RL-Kernel}
SCRIPTS=$RL_KERNEL_DIR/scripts/h3_verl_omni
COMMIT=$(pin rl_kernel.commit) TREE=$(pin rl_kernel.tree)
# The lock decides the versions, not variables left over in the caller's shell.
unset RLK_ROOT H3_REPO
VERL_OMNI_REPO=$(pin verl_omni.repo) VERL_OMNI_COMMIT=$(pin verl_omni.commit)
H3_REVISION=$(pin assets.minimax_h3.revision)
export H3_E2E_ROOT VERL_OMNI_REPO VERL_OMNI_COMMIT H3_REVISION

check_source() {
  [[ -e $RL_KERNEL_DIR/.git ]] || die "no RL-Kernel at $RL_KERNEL_DIR; run: run.sh fetch"
  local head tree
  head=$(git -C "$RL_KERNEL_DIR" rev-parse HEAD)
  tree=$(git -C "$RL_KERNEL_DIR" rev-parse 'HEAD^{tree}')
  [[ $head == "$COMMIT" && $tree == "$TREE" ]] || die "RL-Kernel at $RL_KERNEL_DIR is $head, the lock has $COMMIT"
  [[ -z $(git -C "$RL_KERNEL_DIR" status --porcelain --untracked-files=no) ]] || die "$RL_KERNEL_DIR has local changes"
}

fresh_output() { # a finished run is never overwritten
  [[ -z ${RUN_TAG:-} ]] || ! compgen -G "${OUT_DIR:-$H3_E2E_ROOT/runs}/$1-*-$RUN_TAG/run_info.txt" > /dev/null \
    || die "RUN_TAG=$RUN_TAG already has a finished $1 run; choose another tag"
}

case $action in
  plan)
    what=${1:-gate}
    variant "$what"
    [[ $what == gate ]] && steps=2 || steps=${STEPS:-8}
    cat << EOF
Plan only: nothing is downloaded, written or started.
RL-Kernel    $COMMIT (tree $TREE)
             -> $RL_KERNEL_DIR
verl-omni    $VERL_OMNI_COMMIT ($VERL_OMNI_REPO)
MiniMax-H3   $(pin assets.minimax_h3.repo)@$H3_REVISION
environment  ${CONTAINER:-Python $(pin runtime.python) env in ${H3_VENV:-$H3_E2E_ROOT/venv}}
workspace    $H3_E2E_ROOT
run          $what, $steps steps, 8 GPUs, output in ${OUT_DIR:-$H3_E2E_ROOT/runs}/$what-<layout>-<tag>/
Commands:
  bash $HERE/run.sh fetch
  bash $HERE/run.sh setup
  bash $HERE/run.sh slurm $what -p <partition>   # 2 nodes x 4 GPUs, the measured layout
  bash $HERE/run.sh $what   # or: 1 node x 8 GPUs
  bash $HERE/run.sh verify <run directory>
EOF
    ;;
  fetch)
    if [[ ! -e $RL_KERNEL_DIR ]]; then
      mkdir -p "$RL_KERNEL_DIR"
      git -C "$RL_KERNEL_DIR" init -q
      git -C "$RL_KERNEL_DIR" remote add origin "$(pin rl_kernel.repo)"
    fi
    [[ -e $RL_KERNEL_DIR/.git ]] || die "$RL_KERNEL_DIR exists and is not a git checkout"
    # No commit yet: a new checkout, or a download that was interrupted.
    if ! git -C "$RL_KERNEL_DIR" rev-parse -q --verify HEAD > /dev/null; then
      git -C "$RL_KERNEL_DIR" fetch -q --depth=1 origin "$COMMIT"
      git -C "$RL_KERNEL_DIR" checkout -q --detach FETCH_HEAD
    fi
    check_source
    echo "RL-Kernel $COMMIT at $RL_KERNEL_DIR, tree ok"
    ;;
  setup)
    check_source
    # The image already has the Python env and verl-omni; it still needs the weights and prompts.
    exec bash "$SCRIPTS/setup.sh" "$([[ -n ${CONTAINER:-} ]] && echo data || echo all)"
    ;;
  gate | rr | stock)
    check_source
    fresh_output "$action"
    exec bash "$SCRIPTS/run.sh" "$action" "$@"
    ;;
  slurm)
    variant "${1:-}"
    what=$1
    shift
    check_source
    fresh_output "$what"
    mkdir -p "$H3_E2E_ROOT/runs"
    export VARIANT=$what H3_RECIPE_DIR=$SCRIPTS
    # Options given here come last, so they override these defaults.
    exec sbatch -N 2 --gpus-per-node=4 --export=ALL --output="$H3_E2E_ROOT/runs/slurm-%j.out" "$@" \
      "$SCRIPTS/slurm/h3.sbatch"
    ;;
esac

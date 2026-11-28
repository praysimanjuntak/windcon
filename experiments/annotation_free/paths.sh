# Sourced by the scripts of this folder. The software and data they read come from environment variables, none of
# which has a default:
#   VILLA     a checkout of https://github.com/ScrollPrize/villa at commit 5a4388f, with spiral-fitting/.venv made by
#             `uv sync` in spiral-fitting/ (the fitter) and vesuvius/src present (the winding model's code)
#   WINDCON   a checkout of this repository, with its .venv made by `uv sync` at its root
#   MODEL     the winding model's checkpoint: ckpt_final.pth of https://huggingface.co/scrollprize/winding_model_9um
#   TEAM_DIR  (scoring only) the folder score/fetch_team_scorer.sh filled with the team's scorer and truth
# Each script asks for the ones it uses (need_paths) and stops with exit 2, naming them, while any is unset.

need_paths() {  # need_paths <name>...: exit 2 naming every variable of the list that is unset; make the others absolute
  local v missing=""
  for v in "$@"; do
    if [ -z "${!v:-}" ]; then
      missing="$missing $v"
    else
      printf -v "$v" '%s' "$(abs_path "${!v}")"
    fi
  done
  if [ -n "$missing" ]; then
    echo "set$missing first: VILLA = villa at 5a4388f, WINDCON = this repository, MODEL = the winding model's" \
      "ckpt_final.pth, TEAM_DIR = the folder score/fetch_team_scorer.sh filled (README of" \
      "experiments/annotation_free, 'What it needs'); no default folder is assumed" >&2
    exit 2
  fi
}

abs_path() {  # abs_path <path>: the path, made absolute against the current folder when it is relative
  case $1 in /*) printf '%s\n' "$1" ;; *) printf '%s/%s\n' "$PWD" "$1" ;; esac
}

# How a fit or a store build is started: with SIGINT at its default. A script that runs in the background (a queue
# starts these scripts that way) hands its children an ignored SIGINT, and the fit could then only be killed; with the
# default, `kill -INT <pid of its python>` ends it between two steps with exit 130, which the runners count as a stop.
# GNU env resets the signal from coreutils 8.31; python3 does it otherwise.
if env --default-signal=INT true 2> /dev/null; then
  DEFAULT_INT=(env --default-signal=INT)
  DEFAULT_INT_SHOWN="env --default-signal=INT"
else
  DEFAULT_INT=(python3 -c
    'import os, signal, sys; signal.signal(signal.SIGINT, signal.SIG_DFL); os.execvp(sys.argv[1], sys.argv[1:])')
  DEFAULT_INT_SHOWN="python3 -c '<SIGINT to its default, then exec>'"
fi

villa_run() {  # villa_run <script of experiments/winding_inference> [<argument>...]: the script in villa's
  # spiral-fitting environment, exactly as experiments/winding_inference/run.sh runs it, with VILLA and WINDCON in
  # place of run.sh's fixed folders
  (
    cd "$VILLA/spiral-fitting" || exit 1
    export SPIRAL_SCRIPTS_DIR="$PWD"
    export VC_SHIM_DEVICE="${VC_SHIM_DEVICE:-cuda}"
    export PYTHONPATH="$VILLA/vesuvius/src:$WINDCON/src:$WINDCON/experiments/winding_inference/vc_shim${PYTHONPATH:+:$PYTHONPATH}"
    exec "${DEFAULT_INT[@]}" .venv/bin/python "$WINDCON/experiments/winding_inference/$1" "${@:2}"
  )
}

spiral_fit_run() {  # spiral_fit_run <script of experiments/spiral_fit> [<argument>...]: the script with the python of
  # villa's spiral-fitting environment, from that folder, on the CPU, with windcon's src on the path and MKL's
  # CPU-independent path (with it the team's scorer reproduces its published scores to the last bit); arguments that
  # are paths must be absolute
  (
    cd "$VILLA/spiral-fitting" || exit 1
    export CUDA_VISIBLE_DEVICES="" MKL_CBWR=COMPATIBLE PYTHONDONTWRITEBYTECODE=1
    export PYTHONPATH="$WINDCON/src${PYTHONPATH:+:$PYTHONPATH}"
    exec "${DEFAULT_INT[@]}" .venv/bin/python "$WINDCON/experiments/spiral_fit/$1" "${@:2}"
  )
}

run_or_show() {  # run_or_show <villa_run|spiral_fit_run> <script> [<argument>...]: the call; with DRY=1 the command it
  # would run, printed, and nothing run
  if [ "${DRY:-0}" != 1 ]; then
    "$@"
    return
  fi
  local env=" VC_SHIM_DEVICE=${VC_SHIM_DEVICE:-cuda} PYTHONPATH=$VILLA/vesuvius/src:$WINDCON/src:"
  local script=$WINDCON/experiments/winding_inference/$2
  env+="$WINDCON/experiments/winding_inference/vc_shim"
  if [ "$1" = spiral_fit_run ]; then
    env=" CUDA_VISIBLE_DEVICES= MKL_CBWR=COMPATIBLE PYTHONPATH=$WINDCON/src"
    script=$WINDCON/experiments/spiral_fit/$2
  fi
  printf '(cd %s/spiral-fitting &&%s .venv/bin/python %s' "$VILLA" "$env" "$script"
  [ $# -gt 2 ] && printf ' %q' "${@:3}"
  printf ')\n'
}

need_files() {  # need_files <path>...: every path must exist; with DRY=1 the missing ones are named and the call goes
  # on, else it stops with exit 2 naming them
  local f missing=""
  for f in "$@"; do [ -e "$f" ] || missing="$missing $f"; done
  [ -z "$missing" ] && return 0
  if [ "${DRY:-0}" = 1 ]; then
    echo "(not there now:$missing)"
    return 0
  fi
  echo "missing:$missing" >&2
  exit 2
}

checkpoint_of() {  # checkpoint_of <run dir or checkpoint>: the checkpoint file
  case $1 in *.ckpt) printf '%s\n' "$1" ;; *) printf '%s\n' "$1/checkpoint_fitted.ckpt" ;; esac
}

name_of() {  # name_of <run dir or checkpoint>: the run folder's name, or a checkpoint's own (MSEM6_s1.ckpt: MSEM6_s1)
  local name
  case $1 in
    *.ckpt)
      name=$(basename "$1" .ckpt)
      [ "$name" = checkpoint_fitted ] && name=$(basename "$(dirname "$1")") ;;
    *) name=$(basename "$1") ;;
  esac
  printf '%s\n' "$name"
}

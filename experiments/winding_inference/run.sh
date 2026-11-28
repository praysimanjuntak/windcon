#!/usr/bin/env bash
# Run a script of this folder in villa's spiral-fitting environment, with the vc stand-in on the path:
#   run.sh build_store.py --checkpoint <run>/checkpoint_fitted.ckpt --umbilicus <umbilicus.json> \
#       --volume <chunk cache folder> --model <ckpt_final.pth> --out <store folder> [...]
#   run.sh transfer_check.py --fine <zarr URL> --coarse <zarr URL> --model <ckpt_final.pth> --out <name>.npz
# The model is `hf download scrollprize/winding_model_9um`. A chunk cache folder is the one under
# windcon's data/cache whose SOURCE file names the volume level the fit was made in.
# The scan is interpolated on the GPU; VC_SHIM_DEVICE=cpu does it on the CPU (four times the CPU time,
# but faster when another job shares the GPU).
# The folders come from VILLA (villa at 5a4388f, with spiral-fitting/.venv and vesuvius/src) and WINDCON (this
# repository; default: the checkout holding this script). Without VILLA it reads the author's env.sh, and says so.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
if [ -n "${VILLA:-}" ]; then
  villa=$VILLA
  windcon=${WINDCON:-$(cd "$here/../.." && pwd)}
else
  env_sh=$HOME/Documents/postel/vesuvius_challenge/env.sh  # the author's machines
  if [ ! -f "$env_sh" ]; then
    echo "run.sh: set VILLA (villa at 5a4388f with spiral-fitting/.venv) and WINDCON (this repository)" >&2
    exit 2
  fi
  echo "run.sh: VILLA is not set; using the author's $env_sh" >&2
  source "$env_sh"
  villa=$POSTEL/villa
  windcon=$POSTEL/windcon
fi
script="$1"; shift
cd "$villa/spiral-fitting"
export SPIRAL_SCRIPTS_DIR="$PWD"
export VC_SHIM_DEVICE="${VC_SHIM_DEVICE:-cuda}"
export PYTHONPATH="$villa/vesuvius/src:$windcon/src:$here/vc_shim${PYTHONPATH:+:$PYTHONPATH}"
exec .venv/bin/python "$here/$script" "$@"

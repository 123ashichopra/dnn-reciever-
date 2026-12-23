#!/usr/bin/env bash
# Start ONE DNN demodulator server for the live UE.
#   ./run_server.sh deeprx   DeepRx chain, UNCHANGED: runs exactly  cd ~/deepdemod_tools && python train.py serve
#                            (model ~/deepdemod_tools/model_rx.pt, pipes /tmp/deepdemod_rx)
#   ./run_server.sh ddm      DeepDeMod-NR chain: ~/deepdemod_tools_2, model_ddm.pt, its OWN pipes /tmp/deepdemod_ddm
# Refuses to start when
#   - another DNN server is running (any model, started by this script or by hand, incl. compare_all.py's servers)
#   - any UE (nr-uesoftmodem) is running: start the server first, then the UE with ./run_ue.sh dnn
# The server output is also saved to ~/deepdemod_runs_2/live/server_<model>_<date_time>.log
# Stop with Ctrl-C. Check what runs with ./chain_status.sh
set -u
L=/tmp/dnn_chain
mkdir -p "$L"
LIVE=$HOME/deepdemod_runs_2/live${CFG:+/$CFG}       # CFG=mcs9|mcs16|mcs27: one folder per gNB config
mkdir -p "$LIVE"
PY=$HOME/deepdemod_venv/bin/python
case "${1:-}" in
  deeprx) DIR=$HOME/deepdemod_tools;   PIPE=/tmp/deepdemod_rx
          CMD=(env -u DDRX_MODEL "$PY" train.py serve) ;;      # the original command; DDRX_MODEL unset so it can only load model_rx.pt
  ddm)    DIR=$HOME/deepdemod_tools_2; PIPE=/tmp/deepdemod_ddm
          CMD=(env DDRX_MODEL="$HOME/deepdemod_tools_2/model_ddm.pt" "$PY" -u train.py serve "$PIPE") ;;
  *) echo "usage: $0 deeprx|ddm"; exit 2 ;;
esac

exec 9>"$L/server.lock"
if ! flock -n 9; then
  echo "REFUSED: a DNN server is already running: $(cat "$L/server.info" 2>/dev/null)"; exit 1
fi
if pgrep -f "[t]rain.py serve" >/dev/null; then
  echo "REFUSED: a DNN server started outside this script is running:"; pgrep -af "[t]rain.py serve"; exit 1
fi
if pgrep -x nr-uesoftmodem >/dev/null; then
  echo "REFUSED: a UE (nr-uesoftmodem) is running. Stop it first, then start the server, then ./run_ue.sh dnn"; exit 1
fi
LOG=$LIVE/server_$1_$(date +%m%d_%H%M%S).log
echo "$1 $PIPE pid $$ started $(date +%T)" > "$L/server.info"
trap 'rm -f "$L/server.info"' EXIT
echo "starting the $1 server (pipes $PIPE), log: $LOG"
cd "$DIR" && "${CMD[@]}" 2>&1 | tee -i "$LOG"

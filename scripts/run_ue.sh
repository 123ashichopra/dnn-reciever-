#!/usr/bin/env bash
# Start ONE UE (4x polyphase build ~/oaiOS_dnn_post_fft), 24 PRB, with your usual commands.
#   ./run_ue.sh oai    OAI chain only (no DNN), your normal command:
#                      sudo ./nr-uesoftmodem -O ue.conf -C 3604800000 -r 24 --numerology 1 --ssb 24 -A -60
#   ./run_ue.sh oai4x  baseline for comparing the DNNs: same polyphase front end + DD_STATS counters, OAI's own
#                      demodulator (RX_OS_MODE=1 DD_STATS=1, no DEEPDEMOD_RX)
#   both OAI modes are refused while ANY DNN server is running
#   ./run_ue.sh dnn    DNN chain: needs a server from ./run_server.sh; it uses that server's pipes
#                      deeprx server -> exactly your DeepRx command (DEEPDEMOD_RX=1 = /tmp/deepdemod_rx)
#                      ddm server    -> same command with DEEPDEMOD_RX=/tmp/deepdemod_ddm
# Refuses to start when another UE or an nr_dlsim is running. Stop with Ctrl-C.
# The UE output is also saved to ~/deepdemod_runs_2/live/ue_<chain>_<date_time>.log (python3 compare_live.py reads them).
set -u
L=/tmp/dnn_chain
mkdir -p "$L"
LIVE=$HOME/deepdemod_runs_2/live${CFG:+/$CFG}       # CFG=mcs9|mcs16|mcs27: one folder per gNB config
mkdir -p "$LIVE"
BUILD=$HOME/oaiOS_dnn_post_fft/cmake_targets/ran_build/build
ARGS=(-O ue.conf -C 3604800000 -r 24 --numerology 1 --ssb 24 -A -60)

exec 8>"$L/ue.lock"
if ! flock -n 8; then echo "REFUSED: a UE started by this script is already running"; exit 1; fi
if pgrep -x nr-uesoftmodem >/dev/null; then echo "REFUSED: a UE is already running:"; pgrep -af nr-uesoftmodem; exit 1; fi
if pgrep -x nr_dlsim >/dev/null; then echo "REFUSED: nr_dlsim is running (simulation / compare_all.py); wait for it or stop it"; exit 1; fi

server_up() {                           # 0 if a DNN server runs (from run_server.sh or by hand)
  ! flock -n "$L/server.lock" true 2>/dev/null && return 0
  pgrep -f "[t]rain.py serve" >/dev/null
}

run() {                                 # run the UE, keep a copy of its output (line-buffered so nothing is lost on Ctrl-C)
  local log=$LIVE/ue_$1_$(date +%m%d_%H%M%S).log; shift
  { echo "# chain $CHAIN | started $(date '+%F %T') | $*"; } > "$log"
  echo "log: $log"
  cd "$BUILD" && sudo "$@" 2>&1 | tee -i -a "$log"
}

case "${1:-}" in
  oai|oai4x)
    if server_up; then
      echo "REFUSED: a DNN server is running ($(cat "$L/server.info" 2>/dev/null || pgrep -af '[t]rain.py serve'))."
      echo "         Stop it (Ctrl-C in its terminal) before running an OAI chain."; exit 1
    fi
    if [ "$1" = oai ]; then
      CHAIN="OAI (your normal command)"; echo "$CHAIN"
      run oai stdbuf -oL ./nr-uesoftmodem "${ARGS[@]}"
    else
      CHAIN="OAI demodulator, polyphase + DD_STATS (baseline)"; echo "$CHAIN"
      run oai4x RX_OS_MODE=1 DD_STATS=1 stdbuf -oL ./nr-uesoftmodem "${ARGS[@]}" -q
    fi ;;
  dnn)
    if flock -n "$L/server.lock" true 2>/dev/null; then
      echo "REFUSED: no server from ./run_server.sh is running. Start one first: ./run_server.sh deeprx   or   ./run_server.sh ddm"
      exit 1
    fi
    read -r model pipe _ < "$L/server.info"
    case "$model" in
      deeprx) RXENV=DEEPDEMOD_RX=1 ;;                 # your DeepRx command, unchanged
      ddm)    RXENV=DEEPDEMOD_RX=$pipe ;;
      *) echo "REFUSED: cannot tell which server is running ($L/server.info)"; exit 1 ;;
    esac
    CHAIN="DNN $model, pipes $pipe"; echo "DNN chain: $model server, pipes $pipe"
    run "$model" RX_OS_MODE=1 DD_STATS=1 "$RXENV" stdbuf -oL ./nr-uesoftmodem "${ARGS[@]}" -q ;;
  *) echo "usage: $0 oai|oai4x|dnn"; exit 2 ;;
esac

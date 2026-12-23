#!/usr/bin/env bash
# What is running right now: DNN server (which model, which pipes), UE, nr_dlsim.
L=/tmp/dnn_chain
mkdir -p "$L"
if ! flock -n "$L/server.lock" true 2>/dev/null; then
  echo "DNN server (run_server.sh): $(cat "$L/server.info" 2>/dev/null)"
else
  echo "DNN server (run_server.sh): none"
fi
echo "train.py serve processes:"; pgrep -af "[t]rain.py serve" | sed 's/^/  /' || true
pgrep -af "[t]rain.py serve" >/dev/null || echo "  none"
for f in /tmp/deepdemod_rx /tmp/deepdemod_ddm; do
  [ -s "$f/server.lock" ] && echo "lock in $f: $(cat "$f/server.lock")"
done
echo "UE (nr-uesoftmodem):"; pgrep -af nr-uesoftmodem | sed 's/^/  /'; pgrep -x nr-uesoftmodem >/dev/null || echo "  none"
echo "nr_dlsim:"; pgrep -x nr_dlsim >/dev/null && echo "  $(pgrep -x nr_dlsim | wc -l) running" || echo "  none"

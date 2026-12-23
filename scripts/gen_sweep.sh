#!/bin/bash
# STAGE 1: generate labelled data with OAI's simulator, one folder per SNR.
#
# usage:  ./gen_sweep.sh [frames_per_snr] [mcs]      e.g.  ./gen_sweep.sh 50 0
#   frames_per_snr : how many simulated slots per SNR point (each slot = 7344 QPSK symbols)
#   mcs            : 0 = QPSK
# env overrides: NR_DLSIM, OUT, SNRS
#
# Each run needs its own folder because the taps write to ./deepdemod_dataset/ (append mode).
#
# ---- GRID mode (DeepRx-style neural receiver, 4x polyphase tree) ----
# usage:  ./gen_sweep.sh grid [slots_per_point]        e.g.  ./gen_sweep.sh grid 100
#   One nr_dlsim run per (channel, DMRS symbols, MCS, SNR) point, polyphase on (RX_OS_MODE=1), whole-slot
#   grid tap on (DEEPDEMOD_GRID_DUMP). Each run gets its own folder <chan>_dmrs<1|2>_mcs<m>_snr<s>/ with
#   grid.bin + labels.bin + run.log. Existing folders are SKIPPED, never deleted (so a stopped sweep can resume).
# env overrides: NR_DLSIM, OUT (default ~/deepdemod_runs_2/grid4x), JOBS (parallel runs, default 8),
#                CHANS ("awgn A B C"), MCSS ("9 16 24"),
#                SNRS_QPSK ("-10 2 10"), SNRS_16QAM ("-4 2 18"), SNRS_64QAM ("2 2 26")  = seq arguments lo step hi
#   e.g. the 3 live gNB configs at their real SNRs:
#   OUT=~/deepdemod_runs_2/grid4x_v2 MCSS="9 16 27" SNRS_QPSK="-4 2 24" SNRS_16QAM="4 2 30" SNRS_64QAM="12 2 36" ./gen_sweep.sh grid 100
#   SNR in dlsim -s units; the polyphase receiver sees about +6 dB more (see dlsim.c).
if [ "$1" = "grid" ]; then
  NR_DLSIM=${NR_DLSIM:-$HOME/oaiOS_dnn_post_fft/cmake_targets/ran_build/build/nr_dlsim}
  OUT=${OUT:-$HOME/deepdemod_runs_2/grid4x}
  SLOTS=${2:-100}
  JOBS=${JOBS:-8}
  CHANS=${CHANS:-"awgn A B C"}
  MCSS=${MCSS:-"9 16 24"}
  [ -x "$NR_DLSIM" ] || { echo "nr_dlsim not found at $NR_DLSIM"; exit 1; }
  mkdir -p "$OUT"
  for c in $CHANS; do
    for nd in 1 2; do
      for m in $MCSS; do
        # SNR lists per modulation; override with SNRS_QPSK / SNRS_16QAM / SNRS_64QAM="lo step hi"
        if   [ "$m" -le 9 ];  then snrs=$(seq ${SNRS_QPSK:--10 2 10})    # QPSK
        elif [ "$m" -le 16 ]; then snrs=$(seq ${SNRS_16QAM:--4 2 18})    # 16QAM
        else                       snrs=$(seq ${SNRS_64QAM:-2 2 26}); fi # 64QAM
        for s in $snrs; do
          d="$OUT/${c}_dmrs${nd}_mcs${m}_snr${s}"
          [ -e "$d" ] && { echo "skip (exists) $d"; continue; }
          mkdir -p "$d"
          g=""; [ "$c" != "awgn" ] && g="-g$c"
          hi=$(python3 -c "print($s + 0.1)")
          while [ "$(jobs -r | wc -l)" -ge "$JOBS" ]; do wait -n; done
          # -v1: one HARQ round; -U 2 0 <0|1>: mapping type A, 0 or 1 additional DMRS = 1 or 2 pilot symbols
          ( cd "$d" && RX_OS_MODE=1 DEEPDEMOD_GRID_DUMP="$d" "$NR_DLSIM" -m1 -R24 -b24 -e"$m" $g -n"$SLOTS" \
              -s"$s" -S"$hi" -v1 -U 2 0 $((nd - 1)) > run.log 2>&1
            echo "$(basename "$d"): $(stat -c %s "$d/grid.bin" 2>/dev/null || echo 0) bytes of grid" ) &
        done
      done
    done
  done
  wait
  echo "done -> $OUT   (next: python3 validate.py $OUT)"
  exit 0
fi

NR_DLSIM=${NR_DLSIM:-$HOME/openairinterface5g-deepdemod/cmake_targets/ran_build/build/nr_dlsim}
OUT=${OUT:-$HOME/deepdemod_runs_2/qpsk}
FRAMES=${1:-50}
MCS=${2:-0}
# Below about -2 dB the UE starts missing whole slots (no PDCCH detection), so the RX file gets
# fewer slots than the TX file and pairing by position breaks. Stay at -2 dB or above.
SNRS=${SNRS:-"-2 0 2 4 6 8 10 12 14"}

[ -x "$NR_DLSIM" ] || { echo "nr_dlsim not found at $NR_DLSIM"; exit 1; }
[ -n "$OUT" ] || { echo "OUT is empty"; exit 1; }

for s in $SNRS; do
  d="$OUT/snr_$s"
  rm -rf "$d"
  mkdir -p "$d/deepdemod_dataset"
  # nr_dlsim loops "for (SNR = snr0; SNR < snr1; SNR += 0.2)", so -S must be slightly above -s
  hi=$(python3 -c "print($s + 0.1)")
  ( cd "$d" && DEEPDEMOD_DUMP=1 "$NR_DLSIM" -n"$FRAMES" -s"$s" -S"$hi" -m1 -R51 -b51 -e"$MCS" -v1 > run.log 2>&1 )   # -v1: one HARQ round, so TX and RX stay 1:1
  echo "SNR $s dB -> $d  ($(stat -c %s "$d/deepdemod_dataset/rxdataF_comp.bin" 2>/dev/null || echo 0) bytes of received symbols)"
done

#!/usr/bin/env python3
"""STAGE 4c: block error rate (BLER) of OAI's demapper vs the DNN demapper, through the real LDPC decoder.

usage:  python3 compare_bler.py [slots_per_snr] [snr_low] [snr_high]
        python3 compare_bler.py 500 -4 -1            (default)

It runs nr_dlsim twice with identical settings:
  run A: OAI's own nr_qpsk_llr()           (DEEPDEMOD_ML not set)
  run B: the DNN deepdemod_qpsk_llr()      (DEEPDEMOD_ML=1)
and prints BLER per SNR side by side. The dump taps are OFF in both runs.
-v1 = one HARQ round, so BLER means "first transmission fails".
Each run uses fresh random noise, so small differences are expected; the +-column shows the size of
pure statistical noise (one standard deviation) at that BLER.
"""
import subprocess, os, re, sys, tempfile, math

# =====================================================================================================
# RX mode: coded BLER of OAI's receiver vs the DeepRx-style network (DeepDeMod-RX), 4x polyphase nr_dlsim.
# usage:  python3 compare_bler.py rx <slots_per_snr> <snr_low> <snr_high> <chan awgn|A|B|C> <dmrs 1|2> <mcs> [snr_step]
#         python3 compare_bler.py rx 300 0 12 C 1 16
#   Starts 'train.py serve' (with the same python, so run this with the GPU venv python for GPU inference),
#   then for every SNR point runs nr_dlsim twice with identical settings:
#     run A: OAI's own receiver                 run B: DEEPDEMOD_RX -> DeepRx LLRs into OAI's LDPC decoder
#   One nr_dlsim per SNR point (nr_dlsim stops its own SNR loop early), -v1 = first transmission BLER.
# =====================================================================================================
if len(sys.argv) > 1 and sys.argv[1] == "rx":
    import time, signal
    NR4 = os.path.expanduser(os.environ.get("NR_DLSIM", "~/oaiOS_dnn_post_fft/cmake_targets/ran_build/build/nr_dlsim"))
    n, lo, hi, chan, ndmrs, mcs = int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), sys.argv[5], int(sys.argv[6]), sys.argv[7]
    step = float(sys.argv[8]) if len(sys.argv) > 8 else 1.0
    here = os.path.dirname(os.path.abspath(__file__))
    pipe = tempfile.mkdtemp(prefix="deepdemod_rx_")
    srv = subprocess.Popen([sys.executable, "-u", f"{here}/train.py", "serve", pipe], stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True)
    line = ""
    while "waiting for the UE" not in line:            # server ready (model loaded, pipes created)
        line = srv.stdout.readline()
        assert line, "DeepRx server failed to start (is model_rx.pt there?)"
        print("  server:", line.rstrip())

    def run1(snr, use_rx):
        env = dict(os.environ, RX_OS_MODE="1")
        for k in ("DEEPDEMOD_DUMP", "DEEPDEMOD_ML", "DEEPDEMOD_GRID_DUMP", "DEEPDEMOD_RX"):
            env.pop(k, None)
        if use_rx:
            env["DEEPDEMOD_RX"] = pipe
            # DNN-only mode (the UE default): DeepRx decides every slot; no fallback test mode here
            env.pop("DEEPDEMOD_RX_TIMEOUT_US", None)
            env.pop("DEEPDEMOD_RX_PIPES", None)
        cmd = [NR4, "-m1", "-R24", "-b24", f"-e{mcs}", f"-n{n}", f"-s{snr}", f"-S{snr + 0.1}", "-v1", "-U", "2", "0", str(ndmrs - 1)]
        if chan != "awgn":
            cmd.append(f"-g{chan}")
        with tempfile.TemporaryDirectory() as d:
            p = subprocess.run(cmd, cwd=d, env=env, capture_output=True, text=True)
        for l in p.stdout.splitlines():
            mt = re.match(r"SNR ([-\d.]+): Channel BLER \(([^,)]+)", l)
            if mt:
                return float(mt.group(2))
        return float("nan")

    print(f"\nchannel {chan}, {ndmrs} DMRS symbol(s), MCS {mcs}, {n} slots per SNR, SNR {lo}..{hi} dB step {step} "
          f"(dlsim -s units; polyphase sees ~+6 dB)")
    print(f"{'SNR dB':>7}{'BLER OAI':>11}{'BLER DeepRx':>13}{'DeepRx-OAI':>12}{'noise +-':>10}", flush=True)
    snr = lo
    try:
        while snr <= hi + 1e-9:
            pa, pb = run1(snr, False), run1(snr, True)
            if math.isnan(pa) or math.isnan(pb):
                print(f"{snr:>7.1f}{pa:>11.4f}{pb:>13.4f}   (nan = PDCCH missed in all slots)", flush=True)
            else:
                p = max(min((pa + pb) / 2, 1.0), 0.0)
                sd = math.sqrt(2 * p * (1 - p) / n)
                print(f"{snr:>7.1f}{pa:>11.4f}{pb:>13.4f}{pb - pa:>+12.4f}{sd:>10.4f}"
                      + ("   <- DeepRx better" if pb < pa - sd else ""), flush=True)
            snr += step
    finally:
        srv.send_signal(signal.SIGINT)
        try:
            out = srv.communicate(timeout=10)[0]
        except subprocess.TimeoutExpired:
            srv.kill(); out = srv.communicate()[0]
        for l in out.splitlines():
            if "time per slot" in l:
                print("  server:", l)
        for p_ in ("req", "rsp"):
            if os.path.exists(f"{pipe}/{p_}"):
                os.unlink(f"{pipe}/{p_}")
        os.rmdir(pipe)
    sys.exit(0)

NR = os.path.expanduser(os.environ.get(
    "NR_DLSIM", "~/openairinterface5g-deepdemod/cmake_targets/ran_build/build/nr_dlsim"))
n = int(sys.argv[1]) if len(sys.argv) > 1 else 500
lo = sys.argv[2] if len(sys.argv) > 2 else "-4"
hi = sys.argv[3] if len(sys.argv) > 3 else "-1"

def run(ml):
    env = dict(os.environ)
    env.pop("DEEPDEMOD_DUMP", None)
    env.pop("DEEPDEMOD_ML", None)
    if ml:
        env["DEEPDEMOD_ML"] = "1"
    with tempfile.TemporaryDirectory() as d:
        p = subprocess.run([NR, f"-n{n}", f"-s{lo}", f"-S{hi}", "-m1", "-R51", "-b51", "-e0", "-v1"],
                           cwd=d, env=env, capture_output=True, text=True)
    res = {}
    for line in p.stdout.splitlines():
        mt = re.match(r"SNR ([-\d.]+): Channel BLER \(([^,)]+)", line)
        if mt:
            res[round(float(mt.group(1)), 2)] = float(mt.group(2))
    return res

print(f"slots per SNR: {n}   SNR range: {lo} .. {hi} dB   (this takes a few minutes)")
a = run(False)
print("run A (OAI rule) done")
b = run(True)
print("run B (DNN) done\n")

print(f"{'SNR dB':>7}{'BLER OAI':>11}{'BLER DNN':>11}{'DNN-OAI':>10}{'noise +-':>10}")
for snr in sorted(set(a) & set(b)):
    pa, pb = a[snr], b[snr]
    if math.isnan(pa) or math.isnan(pb):
        print(f"{snr:>7.1f}{'nan':>11}{'nan':>11}")
        continue
    p = max(min((pa + pb) / 2, 1.0), 0.0)
    sd = math.sqrt(2 * p * (1 - p) / n)          # std of the difference of two independent BLER estimates
    print(f"{snr:>7.1f}{pa:>11.4f}{pb:>11.4f}{pb - pa:>+10.4f}{sd:>10.4f}")

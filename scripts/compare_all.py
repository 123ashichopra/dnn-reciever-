#!/usr/bin/env python3
"""BER and BLER of three receivers through the real nr_dlsim chain (4x polyphase UE, LDPC decoder):
     OAI           OAI's own channel estimation + equalization + demapper
     DeepDeMod     DeepDeMod-NR (model_ddm.pt): per-RE MLP, replaces everything after the FFT
     DeepRx        DeepRx (model_rx.pt): ResNet CNN over the slot, replaces everything after the FFT

usage:  ~/deepdemod_venv/bin/python compare_all.py [slots_per_point] [lanes] [out_dir]
        ~/deepdemod_venv/bin/python compare_all.py 500 6 ~/deepdemod_runs_2/bler

Points = the same grid as the training sweep (gen_sweep.sh grid): channel awgn/A/B/C x 1/2 DMRS symbols x
MCS 9/16/24, SNR (dlsim -s) -10..10 / -4..18 / 2..26 dB in 2 dB steps. Each point runs nr_dlsim once per receiver,
with identical settings (-m1 -R24 -b24 -v1 -U 2 0 <dmrs-1>), fresh noise per run.
From each run's output:  BER  = "Channel BER"  = uncoded bit errors of the LLRs fed to LDPC (errors_scrambling)
                         BLER = "Channel BLER" = blocks that fail the CRC after LDPC, first transmission (-v1)
BER is set to NaN at points where the PDCCH was missed in some slot (dlsim's BER is wrong there); BLER is dlsim's
own (failed / decoded slots). The PDCCH is OAI's classical receiver in all three runs.
Each lane has its own nr_dlsim and its own two model servers (train.py serve), so lanes never share a pipe.
Results go to <out_dir>/results.csv (re-running skips points already there), plus a summary and plots.
"""
import os, sys, re, csv, math, time, threading, queue, subprocess, tempfile, signal

N = int(sys.argv[1]) if len(sys.argv) > 1 else 500
LANES = int(sys.argv[2]) if len(sys.argv) > 2 else 6
OUT = os.path.abspath(os.path.expanduser(sys.argv[3] if len(sys.argv) > 3 else "~/deepdemod_runs_2/bler"))
NR4 = os.path.expanduser(os.environ.get("NR_DLSIM", "~/oaiOS_dnn_post_fft/cmake_targets/ran_build/build/nr_dlsim"))
HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = {"DeepDeMod": f"{HERE}/model_ddm.pt", "DeepRx": f"{HERE}/model_rx.pt"}
RX = ["OAI"] + list(MODELS)
# points: env CMP_SNRS="mcs:lo:hi:step,..." (dlsim -s dB), e.g. the 3 live gNB configs:
#   CMP_SNRS="9:-4:24:2,16:4:30:2,27:12:40:2"
SNRS = {9: range(-10, 11, 2), 16: range(-4, 19, 2), 24: range(2, 27, 2)}
if os.environ.get("CMP_SNRS"):
    SNRS = {int(a): range(int(b), int(c) + 1, int(d)) for a, b, c, d in
            (x.split(":") for x in os.environ["CMP_SNRS"].split(","))}
os.makedirs(OUT, exist_ok=True)
CSV = f"{OUT}/results.csv"
FIELDS = ["chan", "dmrs", "mcs", "snr", "rx", "slots", "decoded", "bler", "ber"]
assert os.path.exists(NR4), f"nr_dlsim not found: {NR4}"
# never next to the live chain (one DNN at a time, no GPU/CPU sharing with a real-time UE)
if subprocess.run(["pgrep", "-x", "nr-uesoftmodem"], capture_output=True).returncode == 0 or \
   subprocess.run(["pgrep", "-f", "[t]rain.py serve"], capture_output=True).returncode == 0:
    sys.exit("REFUSED: a UE or a DNN server is running (see ./chain_status.sh); stop it first")
for m in MODELS.values():
    assert os.path.exists(m), f"model not found: {m}"

done = set()
if os.path.exists(CSV):
    with open(CSV) as f:
        for r in csv.DictReader(f):
            done.add((r["chan"], int(r["dmrs"]), int(r["mcs"]), int(r["snr"]), r["rx"]))
jobs = queue.Queue()
n_jobs = 0
for chan in ("awgn", "A", "B", "C"):
    for nd in (1, 2):
        for mcs, snrs in SNRS.items():
            for snr in snrs:
                todo = [rx for rx in RX if (chan, nd, mcs, snr, rx) not in done]
                if todo:
                    jobs.put((chan, nd, mcs, snr, todo)); n_jobs += 1
print(f"{n_jobs} points to run ({len(done)} receiver runs already in {CSV}), {N} slots each, {LANES} lanes", flush=True)

lock = threading.Lock()
servers = []

def start_server(model, pipe, log):
    env = dict(os.environ, DDRX_MODEL=model)
    p = subprocess.Popen([sys.executable, "-u", f"{HERE}/train.py", "serve", pipe], stdout=open(log, "w"),
                         stderr=subprocess.STDOUT, env=env)
    servers.append(p)
    return p

def wait_ready(p, log):
    while True:
        if p.poll() is not None:
            raise RuntimeError(f"model server died, see {log}")
        if "waiting for the UE" in open(log).read():
            return
        time.sleep(0.5)

def run1(chan, nd, mcs, snr, pipe):
    env = dict(os.environ, RX_OS_MODE="1")
    for k in ("DEEPDEMOD_DUMP", "DEEPDEMOD_ML", "DEEPDEMOD_GRID_DUMP", "DEEPDEMOD_RX", "DEEPDEMOD_RX_TIMEOUT_US",
              "DEEPDEMOD_RX_PIPES"):
        env.pop(k, None)
    if pipe:
        env["DEEPDEMOD_RX"] = pipe                     # DNN-only: the network decides every slot
    cmd = [NR4, "-m1", "-R24", "-b24", f"-e{mcs}", f"-n{N}", f"-s{snr}", f"-S{snr + 0.1}", "-v1", "-U", "2", "0", str(nd - 1)]
    if chan != "awgn":
        cmd.append(f"-g{chan}")
    with tempfile.TemporaryDirectory() as d:
        p = subprocess.run(cmd, cwd=d, env=env, capture_output=True, text=True)
    trials = None
    for l in p.stdout.splitlines():
        mt = re.match(r"SNR [-\d.]+: n_errors \((\d+)/(\d+)", l)
        if mt:
            trials = int(mt.group(2))                  # slots whose PDCCH was decoded (round_trials)
        mt = re.match(r"SNR ([-\d.]+): Channel BLER \(([^,)]+)\), Channel BER \(([^,)]+)\)", l)
        if mt:
            # dlsim counts bit errors in EVERY slot (stale LLRs when the PDCCH was missed) but divides by the decoded
            # slots only, so its BER is only valid when no PDCCH was missed
            ber = float(mt.group(3)) if trials == N else float("nan")
            return float(mt.group(2)), ber, trials
    return float("nan"), float("nan"), 0

t_start = time.time()
n_done = [0]

def lane(i):
    base = tempfile.mkdtemp(prefix=f"ddm_cmp{i}_")
    pipes = {}
    for name, model in MODELS.items():
        pipes[name] = f"{base}/{name}"
        log = f"{OUT}/server_lane{i}_{name}.log"
        wait_ready(start_server(model, pipes[name], log), log)
    pipes["OAI"] = None
    while True:
        try:
            chan, nd, mcs, snr, todo = jobs.get_nowait()
        except queue.Empty:
            return
        res = {rx: run1(chan, nd, mcs, snr, pipes[rx]) for rx in todo}
        with lock:
            new = not os.path.exists(CSV)
            with open(CSV, "a", newline="") as f:
                w = csv.DictWriter(f, FIELDS)
                if new:
                    w.writeheader()
                for rx, (bl, be, tr) in res.items():
                    w.writerow(dict(chan=chan, dmrs=nd, mcs=mcs, snr=snr, rx=rx, slots=N, decoded=tr, bler=bl, ber=be))
            n_done[0] += 1
            el = time.time() - t_start
            print(f"[{n_done[0]:>3}/{n_jobs}] {chan:>4} dmrs{nd} mcs{mcs:>2} snr{snr:>4}  "
                  + "  ".join(f"{rx} BLER {bl:.4f} BER {be:.5f}" for rx, (bl, be, _) in res.items())
                  + f"   ({el / 60:.1f} min, ~{el / n_done[0] * (n_jobs - n_done[0]) / 60:.0f} min left)", flush=True)

try:
    th = []
    for i in range(LANES):
        t = threading.Thread(target=lane, args=(i,), daemon=True); t.start(); th.append(t)
        time.sleep(2)                                  # stagger the server start-ups (GPU warm-up)
    for t in th:
        t.join()
finally:
    for p in servers:
        p.send_signal(signal.SIGINT)
    for p in servers:
        try:
            p.wait(timeout=15)
        except subprocess.TimeoutExpired:
            p.kill()

# ---------- summary + plots ----------
rows = list(csv.DictReader(open(CSV)))
tab = {}
for r in rows:
    tab[(r["chan"], int(r["dmrs"]), int(r["mcs"]), int(r["snr"]), r["rx"])] = (float(r["bler"]), float(r["ber"]))
keys = sorted({k[:4] for k in tab}, key=lambda k: (["awgn", "A", "B", "C"].index(k[0]), k[1], k[2], k[3]))
lines = []
lines.append(f"{'chan':>5}{'DMRS':>5}{'MCS':>4}{'SNR':>5}" + "".join(f"{'BLER ' + rx:>16}" for rx in RX)
             + "".join(f"{'BER ' + rx:>15}" for rx in RX))
for k in keys:
    v = [tab.get(k + (rx,), (math.nan, math.nan)) for rx in RX]
    lines.append(f"{k[0]:>5}{k[1]:>5}{k[2]:>4}{k[3]:>5}" + "".join(f"{b:>16.4f}" for b, _ in v)
                 + "".join(f"{e:>15.5f}" for _, e in v))
lines.append("")
lines.append("Mean over all points (same points for every receiver; NaN points = PDCCH missed, left out):")
for rx in RX:
    ok = [k for k in keys if all(not math.isnan(tab.get(k + (q,), (math.nan,))[0]) for q in RX)]
    okb = [k for k in keys if all(not math.isnan(tab.get(k + (q,), (0, math.nan))[1]) for q in RX)]
    if ok:
        lines.append(f"  {rx:>10}: BLER {sum(tab[k + (rx,)][0] for k in ok) / len(ok):.4f} ({len(ok)} points)   "
                     f"BER {sum(tab[k + (rx,)][1] for k in okb) / max(len(okb), 1):.5f} ({len(okb)} points, "
                     f"points with a missed PDCCH left out)")
# required SNR for BLER 10% (linear interpolation), the usual way to compare receivers
lines.append("")
lines.append("SNR (dlsim -s, dB) needed for BLER = 10%:")
lines.append(f"{'chan':>5}{'DMRS':>5}{'MCS':>4}" + "".join(f"{rx:>12}" for rx in RX))
for chan in ("awgn", "A", "B", "C"):
    for nd in (1, 2):
        for mcs in SNRS:
            out = []
            for rx in RX:
                pts = sorted((s, tab[(chan, nd, mcs, s, rx)][0]) for s in SNRS[mcs] if (chan, nd, mcs, s, rx) in tab
                             and not math.isnan(tab[(chan, nd, mcs, s, rx)][0]))
                x = math.nan
                for (s0, b0), (s1, b1) in zip(pts, pts[1:]):
                    if b0 >= 0.1 > b1:
                        x = s0 + (b0 - 0.1) / (b0 - b1) * (s1 - s0); break
                out.append(x)
            lines.append(f"{chan:>5}{nd:>5}{mcs:>4}" + "".join(f"{x:>12.2f}" for x in out))
txt = "\n".join(lines)
open(f"{OUT}/summary.txt", "w").write(txt + "\n")
print("\n" + txt)

try:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sty = {"OAI": ("k", "-", "o"), "DeepDeMod": ("C3", "--", "s"), "DeepRx": ("C0", ":", "^")}
    for metric, j in (("BLER", 0), ("BER", 1)):
        fig, axs = plt.subplots(6, 4, figsize=(18, 24))
        for ci, chan in enumerate(("awgn", "A", "B", "C")):
            for ri, (nd, mcs) in enumerate([(nd, mcs) for nd in (1, 2) for mcs in SNRS]):
                ax = axs[ri][ci]
                for rx in RX:
                    pts = sorted((s, tab[(chan, nd, mcs, s, rx)][j]) for s in SNRS[mcs] if (chan, nd, mcs, s, rx) in tab)
                    if pts:
                        s_, v_ = zip(*pts)
                        c, ls, mk = sty[rx]
                        ax.semilogy(s_, [max(v, 1e-5) for v in v_], color=c, ls=ls, marker=mk, ms=4, mfc="none", label=rx)
                ax.set_title(f"{chan}, {nd} DMRS, MCS {mcs}", fontsize=9)
                ax.grid(True, which="both", alpha=.3); ax.set_xlabel("SNR (dlsim -s, dB)", fontsize=8)
                ax.set_ylabel(metric, fontsize=8)
        axs[0][0].legend(fontsize=8)
        fig.tight_layout(); fig.savefig(f"{OUT}/{metric.lower()}_vs_snr.png", dpi=90)
    print(f"\nsaved: {CSV}  {OUT}/summary.txt  {OUT}/bler_vs_snr.png  {OUT}/ber_vs_snr.png")
except Exception as e:
    print("plot skipped:", e)

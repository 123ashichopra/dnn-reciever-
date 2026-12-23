#!/usr/bin/env python3
"""DeepDeMod-NR against OAI from a compare_all.py results.csv: BLER, retransmissions, BER, per MCS and channel.

usage:  python3 vs_oai.py [results.csv]        default ~/deepdemod_runs_2/bler_v2/results.csv

BLER          first-transmission block error rate after LDPC (nr_dlsim -v1)
retx / 100    retransmissions per 100 blocks = first-transmission BLER x 100 (each failed block is sent again)
BER           uncoded bit errors before LDPC (points where a PDCCH was missed are left out, see compare_all.py)
better/worse  points where the difference is larger than 2 standard deviations of the noise (500 slots per point);
              points where both receivers have BLER 0, or both 1, are not counted (nothing to compare)
SNR@10%       dlsim -s SNR (dB) where BLER falls to 10% (linear interpolation); lower = better; '>' = never reached
"""
import sys, os, csv, math
from collections import defaultdict

F = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/deepdemod_runs_2/bler_v2/results.csv")
DNN = os.environ.get("VS_RX", "DeepDeMod")
t = {}
for r in csv.DictReader(open(F)):
    t[(r["chan"], int(r["dmrs"]), int(r["mcs"]), int(r["snr"]), r["rx"])] = (float(r["bler"]), float(r["ber"]),
                                                                             int(r["slots"]))
pts = sorted({k[:4] for k in t if (k[:4] + ("OAI",)) in t and (k[:4] + (DNN,)) in t})
MOD = {9: "QPSK", 16: "16QAM", 24: "64QAM", 27: "64QAM"}

def snr10(chan, nd, mcs, rx):
    s = sorted((k[3], t[k][0]) for k in t if k[:3] == (chan, nd, mcs) and k[4] == rx and not math.isnan(t[k][0]))
    for (s0, b0), (s1, b1) in zip(s, s[1:]):
        if b0 >= 0.1 > b1:
            return s0 + (b0 - 0.1) / (b0 - b1) * (s1 - s0)
    return math.inf if s and s[-1][1] >= 0.1 else (s[0][0] if s else math.nan)

def fmt_snr(x):
    return "   never" if math.isinf(x) else f"{x:8.1f}"

print(f"{DNN} vs OAI  ({F})\n")
print(f"{'MCS':>4}{'mod':>6}{'chan':>6}{'DMRS':>5} |{'BLER OAI':>9}{DNN:>10} |{'retx/100 OAI':>13}{DNN:>10} |"
      f"{'BER OAI':>9}{DNN:>10} | BLER pts better/worse | SNR@10% OAI {DNN}")
tot = defaultdict(lambda: [0] * 8)
for mcs in sorted({p[2] for p in pts}):
    for chan in ("awgn", "A", "B", "C"):
        for nd in (1, 2):
            ps = [p for p in pts if p[:3] == (chan, nd, mcs)]
            if not ps:
                continue
            bo = [t[p + ("OAI",)][0] for p in ps]; bd = [t[p + (DNN,)][0] for p in ps]
            eo = [t[p + ("OAI",)][1] for p in ps]; ed = [t[p + (DNN,)][1] for p in ps]
            ok = [i for i in range(len(ps)) if not (math.isnan(bo[i]) or math.isnan(bd[i]))]
            okb = [i for i in range(len(ps)) if not (math.isnan(eo[i]) or math.isnan(ed[i]))]
            better = worse = 0
            for i in ok:
                n = t[ps[i] + ("OAI",)][2]
                if (bo[i] == bd[i] == 0) or (bo[i] == bd[i] == 1):
                    continue
                p = (bo[i] + bd[i]) / 2; sd = math.sqrt(max(2 * p * (1 - p) / n, 1e-12))
                better += bd[i] < bo[i] - 2 * sd; worse += bd[i] > bo[i] + 2 * sd
            mbo = sum(bo[i] for i in ok) / len(ok); mbd = sum(bd[i] for i in ok) / len(ok)
            meo = sum(eo[i] for i in okb) / max(len(okb), 1); med = sum(ed[i] for i in okb) / max(len(okb), 1)
            print(f"{mcs:>4}{MOD.get(mcs, '?'):>6}{chan:>6}{nd:>5} |{mbo:>9.4f}{mbd:>10.4f} |{100 * mbo:>13.1f}{100 * mbd:>10.1f} |"
                  f"{meo:>9.5f}{med:>10.5f} |{better:>12} / {worse:<8}|{fmt_snr(snr10(chan, nd, mcs, 'OAI'))}"
                  f"{fmt_snr(snr10(chan, nd, mcs, DNN))}")
            a = tot[mcs]; a[0] += sum(bo[i] for i in ok); a[1] += sum(bd[i] for i in ok); a[2] += len(ok)
            a[3] += sum(eo[i] for i in okb); a[4] += sum(ed[i] for i in okb); a[5] += len(okb); a[6] += better; a[7] += worse
    print()
print("Per MCS, all channels and DMRS settings:")
print(f"{'MCS':>4}{'mod':>6} |{'BLER OAI':>9}{DNN:>10}{'change':>9} |{'BER OAI':>9}{DNN:>10}{'change':>9} | points better / worse")
for mcs, a in sorted(tot.items()):
    bo, bd, eo, ed = a[0] / a[2], a[1] / a[2], a[3] / max(a[5], 1), a[4] / max(a[5], 1)
    print(f"{mcs:>4}{MOD.get(mcs, '?'):>6} |{bo:>9.4f}{bd:>10.4f}{(bd / bo - 1) * 100:>8.0f}% |{eo:>9.5f}{ed:>10.5f}"
          f"{(ed / eo - 1) * 100:>8.0f}% |{a[6]:>8} / {a[7]}")

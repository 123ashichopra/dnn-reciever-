#!/usr/bin/env python3
"""Over-the-air comparison of the live chains, from the logs that run_ue.sh / run_server.sh save.

usage:  python3 compare_live.py [live_dir]            default ~/deepdemod_runs_2/live

Per UE run (ue_<chain>_<date_time>.log) it takes the LAST DD_RXSTATS lines the UE printed (counters are cumulative,
printed every 500 C-RNTI blocks, so up to 499 blocks at the end of a run are not counted):
  per modulation (Qm): first-transmission blocks ok / fail -> over-the-air BLER through OAI's LDPC decoder, retx count
  DNN slots: slots the DNN decided, answers later than 1 ms
Per server run (server_<model>_<date_time>.log): the last 'time per slot' line (avg / max / over 1 ms).
Then the runs of each chain are added up and the chains are compared (95% interval, two-proportion z-test).
A difference only counts when it is larger than the noise AND the runs were made under the same conditions
(same gNB config, antennas not moved, same traffic, runs alternated: ddm, deeprx, ddm, deeprx, ...).
"""
import sys, os, re, glob, math
from collections import defaultdict

LIVE = os.path.abspath(os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/deepdemod_runs_2/live"))
NAMES = {"ddm": "DeepDeMod-NR", "deeprx": "DeepRx", "oai4x": "OAI (polyphase)", "oai": "OAI (normal)"}
QM = re.compile(r"Qm(\d) first tx (\d+) ok (\d+) fail BLER [\d.]+, retx (\d+)")
SL = re.compile(r"DD_RXSTATS slots: DeepRx used (\d+) \(answer > 1 ms: (\d+)\) \| OAI LLRs: DeepRx busy (\d+), "
                r"DeepRx late (\d+), unsupported (\d+)")
TS = re.compile(r"time per slot avg ([\d.]+) ms .*max ([\d.]+) ms, over 1 ms: (\d+)")
SN = re.compile(r"slots (\d+): DeepRx time per slot")

def wilson(k, n, z=1.96):
    if n == 0:
        return math.nan, math.nan
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(c - h, 0), min(c + h, 1)

runs = []
for f in sorted(glob.glob(f"{LIVE}/ue_*.log")):
    chain = re.match(r"ue_(\w+?)_\d{4}_\d{6}\.log", os.path.basename(f))
    if not chain:
        continue
    q, sl = {}, None
    for line in open(f, errors="replace"):
        if "DD_RXSTATS RX_OS_MODE" in line:
            q = {int(m[0]): tuple(map(int, m[1:])) for m in QM.findall(line)}
        m = SL.search(line)
        if m:
            sl = tuple(map(int, m.groups()))
    runs.append((chain.group(1), os.path.basename(f), q, sl))

if not runs:
    sys.exit(f"no UE logs in {LIVE} (start the UE with ./run_ue.sh, it saves them there)")

print(f"UE runs in {LIVE}:")
print(f"{'run':<34}{'chain':<17}{'Qm':>3}{'1st tx':>9}{'fail':>7}{'BLER':>9}{'retx':>7}{'DNN slots':>11}{'>1 ms':>8}")
tot = defaultdict(lambda: [0, 0, 0])          # (chain, qm) -> ok, fail, retx
late = defaultdict(lambda: [0, 0])            # chain -> DNN slots, > 1 ms
for chain, name, q, sl in runs:
    if not q:
        print(f"{name:<34}{NAMES.get(chain, chain):<17}   (no DD_RXSTATS line yet: fewer than 500 data blocks, or no DD_STATS)")
        continue
    for i, (qm, (ok, fail, retx)) in enumerate(sorted(q.items())):
        n = ok + fail
        extra = f"{sl[0]:>11}{sl[1]:>8}" if (sl and i == 0) else ""
        print(f"{name if i == 0 else '':<34}{NAMES.get(chain, chain) if i == 0 else '':<17}{qm:>3}"
              f"{n:>9}{fail:>7}{fail / n if n else math.nan:>9.4f}{retx:>7}{extra}")
        t = tot[(chain, qm)]; t[0] += ok; t[1] += fail; t[2] += retx
    if sl:
        late[chain][0] += sl[0]; late[chain][1] += sl[1]

print("\nServer runs (DNN time per slot, last report of each run):")
srv = sorted(glob.glob(f"{LIVE}/server_*.log"))
for f in srv:
    last, n = None, 0
    for line in open(f, errors="replace"):
        m = TS.search(line)
        if m:
            last = m.groups(); n = int(SN.search(line).group(1)) if SN.search(line) else n
    model = re.match(r"server_(\w+?)_\d{4}_\d{6}\.log", os.path.basename(f))
    nm = NAMES.get(model.group(1), "?") if model else "?"
    if last:
        print(f"  {os.path.basename(f):<36}{nm:<15} {n} slots: avg {last[0]} ms, max {last[1]} ms, over 1 ms: {last[2]}"
              f" ({int(last[2]) / max(n, 1):.1%})")
    else:
        print(f"  {os.path.basename(f):<36}{nm:<15} no timing line yet (fewer than 200 slots)")
if not srv:
    print("  none")

print("\nTotal per chain (first transmissions; 95% interval of the BLER):")
chains = sorted({c for c, _ in tot}, key=lambda c: list(NAMES).index(c) if c in NAMES else 9)
for qm in sorted({q for _, q in tot}):
    print(f"  Qm{qm}:")
    for c in chains:
        if (c, qm) not in tot:
            continue
        ok, fail, retx = tot[(c, qm)]; n = ok + fail
        lo, hi = wilson(fail, n)
        print(f"    {NAMES.get(c, c):<17}{n:>9} blocks  BLER {fail / n:.4f}  [{lo:.4f} .. {hi:.4f}]  retx {retx}")
    # pairwise: is the BLER difference larger than the noise?
    cs = [c for c in chains if (c, qm) in tot]
    for i in range(len(cs)):
        for j in range(i + 1, len(cs)):
            a, b = tot[(cs[i], qm)], tot[(cs[j], qm)]
            na, nb = a[0] + a[1], b[0] + b[1]
            if not na or not nb:
                continue
            pa, pb = a[1] / na, b[1] / nb; p = (a[1] + b[1]) / (na + nb)
            se = math.sqrt(p * (1 - p) * (1 / na + 1 / nb)) if 0 < p < 1 else 0
            z = (pa - pb) / se if se else 0
            better = NAMES.get(cs[j], cs[j]) if pa > pb else NAMES.get(cs[i], cs[i])
            verdict = (f"{better} lower BLER, significant (|z| = {abs(z):.1f})" if abs(z) >= 2
                       else f"no significant difference (|z| = {abs(z):.1f} < 2): run longer")
            print(f"    {NAMES.get(cs[i], cs[i])} vs {NAMES.get(cs[j], cs[j])}: {verdict}")
for c, (n, l) in late.items():
    if n:
        print(f"  {NAMES.get(c, c)}: DNN answers later than 1 ms in {l} of {n} slots ({l / n:.1%})")

# ---- against OAI: retransmissions and decoding failures per 1000 blocks (same counts as fig_ota_retx.png) ----
# retx counts every block the gNB had to send again: decoding failures AND late/missed ACKs (DNN too slow for K1)
def vs_ref(k, n, k0, n0, what):
    """test of k/n against the OAI reference k0/n0: two-proportion test for BLER (at most 1 failure per block),
    Poisson rate test for retransmissions (a block can be sent again several times, so k can exceed n)"""
    if not n or not n0:
        return ""
    if what == "BLER":
        p = (k + k0) / (n + n0)
        se = math.sqrt(p * (1 - p) * (1 / n + 1 / n0)) if 0 < p < 1 else 0
    else:
        se = math.sqrt(k / n ** 2 + k0 / n0 ** 2)
    z = (k / n - k0 / n0) / se if se else 0
    if abs(z) < 2:
        return f"{what}: same as OAI within noise (|z| {abs(z):.1f})"
    return f"{what}: {'LOWER' if z < 0 else 'HIGHER'} than OAI, significant (|z| {abs(z):.1f})"

print("\nAgainst OAI, per modulation (Qm2 = QPSK / MCS 9, Qm4 = 16QAM / MCS 16, Qm6 = 64QAM / MCS 27):")
print("  BLER = first-transmission failures / blocks; retx and fail per 1000 first transmissions")
print("  (over the air there is no BER: the transmitted bits are unknown to the UE; BER comes from simulation)")
ref = next((k for k in ("oai4x", "oai") if any(c == k for c, _ in tot)), None)
for qm in sorted({q for _, q in tot}):
    print(f"  Qm{qm}:  {'chain':<17}{'blocks':>8}{'BLER':>9}{'retx/1000':>11}{'fail/1000':>11}")
    for c in chains:
        if (c, qm) not in tot:
            continue
        ok, fl, rt = tot[(c, qm)]; n = ok + fl
        print(f"         {NAMES.get(c, c):<17}{n:>8}{fl / max(n, 1):>9.4f}{1000 * rt / max(n, 1):>11.2f}{1000 * fl / max(n, 1):>11.2f}")
    if ref and (ref, qm) in tot:
        ok0, fl0, rt0 = tot[(ref, qm)]; n0 = ok0 + fl0
        for c in chains:
            if c == ref or (c, qm) not in tot:
                continue
            ok, fl, rt = tot[(c, qm)]; n = ok + fl
            print(f"         -> {NAMES.get(c, c)}  {vs_ref(fl, n, fl0, n0, 'BLER')} | {vs_ref(rt, n, rt0, n0, 'retx')}")
if not ref:
    print("  (no OAI run yet: ./run_ue.sh oai4x gives the OAI baseline with the same counters)")

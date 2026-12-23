#!/usr/bin/env python3
"""STAGE 2: validate the recorded data.

usage:  python3 validate.py ~/deepdemod_runs_2/qpsk          (all snr_* folders inside)
        python3 validate.py deepdemod_dataset              (a single dataset folder)

Per folder it checks:
  counts   : received points == sent points == label pairs == OAI soft-bit pairs
  chk1     : label bits agree with the transmitted QPSK points (0 mismatches expected)
  BER_rx   : bit errors if we just look at the SIGN of the received I and Q
  BER_llr  : bit errors using OAI's own soft bits (sign)
  llr==I>>4: OAI's soft bit is exactly received>>4 (confirms what OAI's demapper does)
Bit convention (OAI QPSK): bit0 = 0 -> I>0, bit1 = 0 -> Q>0 ; so "value < 0" means bit 1.

GRID mode (DeepRx-style receiver, 4x tree): if the folder holds grid.bin, or sub-folders that do
(from ./gen_sweep.sh grid), it checks per run folder:
  pairs    : grid records that have a matching label record (same index, same bit count)
  BER_llr  : bit errors of OAI's own soft bits against the true (scrambled) bits
  mask_ok  : data-RE count of the mask == number of LLRs / Qm in every record
  CRC_ok   : how many slots OAI decoded correctly
File formats (written by nr_dlsch_demodulation.c and dlsim.c, env DEEPDEMOD_GRID_DUMP):
  grid.bin   : int32 hdr[16] | Y c16[nbRx][14][F] | pilot c16[14][F] (OAI conj form) | mask u8[14][F] | OAI llr int16[n]
               hdr = magic, idx, frame, slot, nb_rb, F, start_sym, nb_sym, dmrs_pos, dmrs_type, n_cdm, qm, nbRx, n, 0, 0
               mask: 0 = not PDSCH, 1 = data RE (LLR order: symbol by symbol, subcarrier ascending), 2 = DMRS, 3 = other
  labels.bin : int32 hdr[8] | float[2] | uint8 bits[n]
               hdr = magic, idx, n, mcs, qm, trial, round, oai_crc_ok ; float = SNR (dlsim -s), channel_model
"""
import sys, os, glob, re
import numpy as np

# ---------------- GRID mode: reader (also imported by train.py) ----------------
GRID_MAGIC, LAB_MAGIC, NSYM = 0x31444444, 0x4C444444, 14

def _read_exact(f, n):
    """read exactly n bytes (a pipe can return less per read); None if the writer closed"""
    b = bytearray()
    while len(b) < n:
        c = f.read(n - len(b))
        if not c:
            return None
        b += c
    return bytes(b)

def read_grid_record(f):
    """one grid record from an open binary stream (dataset file or the DeepDeMod-RX request pipe); None at the end"""
    h = _read_exact(f, 64)
    if h is None:
        return None
    hdr = np.frombuffer(h, np.int32)
    assert hdr[0] == GRID_MAGIC, "bad grid record"
    F, nbrx, n = int(hdr[5]), int(hdr[12]), int(hdr[13])
    body = _read_exact(f, 4 * nbrx * NSYM * F + 4 * NSYM * F + NSYM * F + 2 * n)
    if body is None:
        return None
    o1, o2, o3 = 4 * nbrx * NSYM * F, 4 * nbrx * NSYM * F + 4 * NSYM * F, 4 * nbrx * NSYM * F + 5 * NSYM * F
    Y = np.frombuffer(body[:o1], np.int16).astype(np.float32).reshape(nbrx, NSYM, F, 2)
    P = np.frombuffer(body[o1:o2], np.int16).astype(np.float32).reshape(NSYM, F, 2)
    M = np.frombuffer(body[o2:o3], np.uint8).reshape(NSYM, F)
    L = np.frombuffer(body[o3:], np.int16)
    return dict(idx=int(hdr[1]), frame=int(hdr[2]), slot=int(hdr[3]), F=F, start=int(hdr[6]), nsym=int(hdr[7]),
                dmrs_pos=int(hdr[8]), qm=int(hdr[11]), nbrx=nbrx, Y=Y[..., 0] + 1j * Y[..., 1],
                P=P[..., 0] + 1j * P[..., 1], M=M, llr=L)

def read_grid(path):
    recs = []
    with open(path, "rb") as f:
        while (r := read_grid_record(f)) is not None:
            recs.append(r)
    return recs

def read_labels(path):
    recs = {}
    with open(path, "rb") as f:
        while True:
            h = f.read(40)
            if len(h) < 40:
                break
            hdr, ex = np.frombuffer(h[:32], np.int32), np.frombuffer(h[32:], np.float32)
            assert hdr[0] == LAB_MAGIC, f"{path}: bad labels record"
            n = int(hdr[2])
            recs[int(hdr[1])] = dict(n=n, mcs=int(hdr[3]), qm=int(hdr[4]), oai_ok=int(hdr[7]), snr=float(ex[0]),
                                     bits=np.frombuffer(f.read(n), np.uint8))
    return recs

def load_grid_pairs(d):
    """grid records of one run folder, each with its true bits, SNR, MCS and OAI CRC result added"""
    if not (os.path.exists(f"{d}/grid.bin") and os.path.exists(f"{d}/labels.bin")):
        return []
    lab, out = read_labels(f"{d}/labels.bin"), []
    for r in read_grid(f"{d}/grid.bin"):
        l = lab.get(r["idx"])
        if l is not None and l["n"] == len(r["llr"]):
            r.update(bits=l["bits"], snr=l["snr"], mcs=l["mcs"], oai_ok=l["oai_ok"])
            out.append(r)
    return out

def grid_folders(arg):
    return sorted(os.path.dirname(p) for p in glob.glob(f"{arg}/grid.bin") + glob.glob(f"{arg}/*/grid.bin"))

def check_grid(arg):
    print(f"{'run folder':<34}{'records':>8}{'pairs':>7}{'Qm':>4}{'BER_llr':>10}{'mask_ok':>9}{'CRC_ok':>9}")
    ok = True
    for d in grid_folders(arg):
        p = load_grid_pairs(d)
        n_rec = len(read_grid(f"{d}/grid.bin"))
        if not p:
            print(f"{os.path.basename(d):<34}{n_rec:>8}{0:>7}   <-- PROBLEM (no pairs)"); ok = False; continue
        bits = np.concatenate([r["bits"] for r in p])
        hard = np.concatenate([(r["llr"] < 0) for r in p]).astype(np.uint8)
        mask_ok = all((r["M"] == 1).sum() * r["qm"] == len(r["llr"]) for r in p)
        good = mask_ok and len(p) == n_rec
        ok &= good
        print(f"{os.path.basename(d):<34}{n_rec:>8}{len(p):>7}{p[0]['qm']:>4}{(hard != bits).mean():>10.4f}"
              f"{str(mask_ok):>9}{sum(r['oai_ok'] for r in p):>5}/{len(p):<4}" + ("" if good else "   <-- PROBLEM"))
    print("\nRESULT:", "ALL GRID CHECKS PASSED" if ok else "SOMETHING FAILED")
    sys.exit(0 if ok else 1)

def load(d):
    rx   = np.fromfile(f"{d}/rxdataF_comp.bin",   np.int16).reshape(-1, 2)
    txs  = np.fromfile(f"{d}/tx_mod_symbs.bin",   np.int16).reshape(-1, 2)
    bits = np.fromfile(f"{d}/scrambled_bits.bin", np.uint8).reshape(-1, 2)
    llr  = np.fromfile(f"{d}/oai_llr.bin",        np.int16).reshape(-1, 2)
    return rx, txs, bits, llr

def check(d):
    rx, txs, bits, llr = load(d)
    counts_ok = len(rx) == len(txs) == len(bits) == len(llr)
    if not counts_ok:
        return dict(n=len(rx), counts=False)
    return dict(
        n=len(rx), counts=True,
        chk1=int(((txs < 0) != bits).sum()),
        ber_rx=float(((rx < 0) != bits).mean()),
        ber_llr=float(((llr < 0) != bits).mean()),
        shift=bool((llr == (rx >> 4)).all()),
    )

def main():
    arg = os.path.abspath(os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "deepdemod_dataset"))
    if grid_folders(arg):        # GRID mode (DeepRx-style receiver data)
        check_grid(arg)
    folders = sorted(glob.glob(f"{arg}/snr_*/deepdemod_dataset"),
                     key=lambda p: float(re.search(r"snr_(-?[\d.]+)", p).group(1)))
    if not folders:
        folders = [arg]
    print(f"{'folder':<28}{'symbols':>9}{'counts':>8}{'chk1':>6}{'BER_rx':>10}{'BER_llr':>10}{'llr==rx>>4':>12}")
    ok = True
    for d in folders:
        name = re.search(r"(snr_-?[\d.]+)", d).group(1) if "snr_" in d else os.path.basename(d)
        r = check(d)
        if not r["counts"]:
            print(f"{name:<28}{r['n']:>9}{'BAD':>8}"); ok = False; continue
        good = r["chk1"] == 0 and r["shift"] and r["ber_rx"] == r["ber_llr"]
        ok &= good
        print(f"{name:<28}{r['n']:>9}{'ok':>8}{r['chk1']:>6}{r['ber_rx']:>10.4f}{r['ber_llr']:>10.4f}{str(r['shift']):>12}"
              + ("" if good else "   <-- PROBLEM"))
    print("\nRESULT:", "ALL CHECKS PASSED" if ok else "SOMETHING FAILED")
    sys.exit(0 if ok else 1)

if __name__ == "__main__":   # guard added so train.py can import the grid reader without running the checks
    main()

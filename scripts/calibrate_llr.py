#!/usr/bin/env python3
"""STAGE 3b: turn the DNN output into OAI-style soft bits (LLRs) and check them.

usage:  python3 calibrate_llr.py [runs_dir]

Background (plain words):
  - The DNN outputs, per bit, a number z ("logit"): z > 0 means "bit is 1", z < 0 means "bit is 0".
  - OAI's decoder wants an integer soft bit with the OPPOSITE sign convention: positive = bit 0,
    negative = bit 1 (for QPSK OAI just uses received_value >> 4).
  - So OAI-style soft bit = -z * k, rounded to an integer, where k is a single scale factor.
  - We find k by least squares against OAI's own soft bits (oai_llr.bin) on the TEST slots only.

It prints:
  - k and how well the DNN soft bits correlate with OAI's
  - per SNR: BER using OAI's soft bits vs BER using the converted DNN soft bits, and how many
    hard decisions differ
  - typical soft-bit size (mean |value|) for both, so you can see the scale is comparable
It saves S and k to calib.json (needed by the C implementation later).
Tie rule (same as OAI): a soft bit of exactly 0 is read as bit 0, i.e. "value < 0" means bit 1.
"""
import sys, os, glob, re, json
import numpy as np
import torch, torch.nn as nn

here = os.path.dirname(os.path.abspath(__file__))
runs = os.path.abspath(os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/deepdemod_runs_2/qpsk"))

ck = torch.load(f"{here}/model.pt")
S = float(ck["S"])
net = nn.Sequential(                                  # must be identical to train.py
    nn.Linear(2, 40), nn.ReLU(),
    nn.Linear(40, 20), nn.ReLU(),
    nn.Linear(20, 7), nn.ReLU(),
    nn.Linear(7, 5), nn.ReLU(),
    nn.Linear(5, 2))
net.load_state_dict(ck["state"]); net.eval()

folders = sorted(glob.glob(f"{runs}/snr_*/deepdemod_dataset"),
                 key=lambda p: float(re.search(r"snr_(-?[\d.]+)", p).group(1)))
assert folders, f"no snr_* folders in {runs}"

data = {}                                             # snr -> (neg_z, oai_llr, bits)
with torch.no_grad():
    for d in folders:
        snr = float(re.search(r"snr_(-?[\d.]+)", d).group(1))
        rx = np.fromfile(f"{d}/rxdataF_comp.bin", np.int16).reshape(-1, 2)
        llr = np.fromfile(f"{d}/oai_llr.bin", np.int16).reshape(-1, 2)
        bits = np.fromfile(f"{d}/scrambled_bits.bin", np.uint8).reshape(-1, 2)
        cut = int(0.8 * len(rx))                      # same split as train.py: last 20% = test
        z = net(torch.tensor(rx[cut:].astype(np.float32) / S)).numpy().astype(np.float64)
        data[snr] = (-z, llr[cut:].astype(np.float64), bits[cut:])

neg = np.concatenate([v[0] for v in data.values()]).ravel()
oai = np.concatenate([v[1] for v in data.values()]).ravel()
k = float((oai * neg).sum() / (neg * neg).sum())      # least squares: oai ~= k * (-z)
corr = float(np.corrcoef(neg, oai)[0, 1])
print(f"input scale S = {S:.3f}")
print(f"fitted scale  k = {k:.4f}   (soft bit = round(-z * k))")
print(f"correlation between -z and OAI soft bits: {corr:.4f}  (1.0 = perfectly proportional)\n")

print(f"{'SNR dB':>7}{'BER OAI llr':>14}{'BER DNN llr':>14}{'decisions differ':>18}{'mean|OAI|':>11}{'mean|DNN|':>11}")
all_diff = 0
for snr in sorted(data):
    nz, l, b = data[snr]
    mine = np.clip(np.floor(nz * k), -32768, 32767)
    dec_oai, dec_dnn = (l < 0), (mine < 0)
    ber_o, ber_d = float((dec_oai != b).mean()), float((dec_dnn != b).mean())
    diff = int((dec_oai != dec_dnn).sum()); all_diff += diff
    print(f"{snr:>7.0f}{ber_o:>14.5f}{ber_d:>14.5f}{diff:>18,}{np.abs(l).mean():>11.2f}{np.abs(mine).mean():>11.2f}")
print(f"\ntotal hard decisions that differ from OAI: {all_diff:,} of {neg.size:,} ({100 * all_diff / neg.size:.4f}%)")

with open(f"{here}/calib.json", "w") as f:
    json.dump({"S": S, "k": k}, f)
print(f"saved: {here}/calib.json")

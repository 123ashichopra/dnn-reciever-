#!/usr/bin/env python3
"""STAGE 4b: check that the C implementation of the DNN gives the same numbers as Python.

usage:  python3 verify_c.py <dataset_folder>

The folder must come from a run with BOTH  DEEPDEMOD_DUMP=1  and  DEEPDEMOD_ML=1  :
  rxdataF_comp.bin = the received points (input)
  oai_llr.bin      = the soft bits that came out of nr_dlsch_llr(), which in that run is the C DNN

We recompute the soft bits in Python (float32, same formula as the C code) and compare.
Expected: identical, or at most +-1 on a tiny fraction of values (float rounding at an integer boundary).
"""
import sys, os, json
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
d = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "deepdemod_dataset")
m = np.load(f"{here}/model_qpsk_awgn.npz")
c = json.load(open(f"{here}/calib_qpsk_awgn.json"))
S, k = np.float32(m["S"]), np.float32(c["k"])

rx = np.fromfile(f"{d}/rxdataF_comp.bin", np.int16).reshape(-1, 2).astype(np.float32)
c_llr = np.fromfile(f"{d}/oai_llr.bin", np.int16).reshape(-1, 2).astype(np.int32)
assert len(rx) == len(c_llr), f"count mismatch: {len(rx)} vs {len(c_llr)}"

h = rx / S
for i in range(5):
    h = h @ m[f"w{i}"].astype(np.float32).T + m[f"b{i}"].astype(np.float32)
    if i < 4:
        h = np.maximum(h, 0)
py_llr = np.clip(np.floor(-h * k), -32768, 32767).astype(np.int32)

diff = np.abs(py_llr - c_llr)
same = float((diff == 0).mean())
print(f"values compared      : {diff.size:,}")
print(f"identical            : {100 * same:.4f} %")
print(f"max |C - Python|     : {int(diff.max())}")
print(f"sign disagreements   : {int(((py_llr < 0) != (c_llr < 0)).sum())}")
print(f"mean |soft bit| C/Py : {np.abs(c_llr).mean():.3f} / {np.abs(py_llr).mean():.3f}")
ok = same > 0.999 and diff.max() <= 1
print("\nRESULT:", "C MATCHES PYTHON" if ok else "MISMATCH - the C port is not equal to the trained model")
sys.exit(0 if ok else 1)

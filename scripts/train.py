#!/usr/bin/env python3
"""STAGE 3: train a small DNN demapper and compare it with OAI's rule.

usage:  python3 train.py [runs_dir] [epochs]
        python3 train.py ~/deepdemod_runs_2/qpsk 15

What it does, step by step:
  1. Load every snr_* folder: received points [I,Q] (input) and the transmitted bits (answer).
  2. Per SNR, the first 80% of the slots are used for TRAINING and the last 20% for TESTING.
     The network never sees the test slots while training.
  3. Train a DeepDeMod-style network 2 -> 40 -> 20 -> 7 -> 5 -> 2 (ReLU) with binary cross-entropy.
  4. On the test slots, per SNR, compare the bit error rate (BER) of
        - the DNN (sigmoid output > 0.5  ->  bit 1)
        - OAI's rule (sign of I and Q, i.e. what I>>4 does)
  5. Save the weights (model.pt, model.npz) and a plot (ber_vs_snr.png).

Pass mark for QPSK in plain noise: DNN BER equals the OAI rule BER at every SNR
(the sign rule is already optimal there, so equal is the best any model can do).
"""
import sys, os, glob, re, time
import numpy as np
import torch, torch.nn as nn

# =====================================================================================================
# RX mode: DeepRx-style neural receiver (Honkala, Korpi, Huttunen, Nokia) for the 4x polyphase UE.
# usage:  python3 train.py rx [runs_dir] [epochs] [width]
#         python3 train.py rx ~/deepdemod_runs_2/grid4x 10 0.5
# Data: run folders from  ./gen_sweep.sh grid  (checked with validate.py).
# Input per slot (paper Fig. 2), 1 RX antenna -> 6 real channels over the 14 x 288 grid:
#   Y  = received grid after the polyphase FFT, divided by the RMS of the received DMRS (one scale per slot)
#   Xp = known DMRS pilot values (unit power) at the DMRS REs, 0 elsewhere
#   Hr = Y * conj(Xp) = raw channel estimate at the DMRS REs, 0 elsewhere
# Network (paper Table I): Conv 3x3 -> 11 pre-activation ResNet blocks (BN, ReLU, depthwise-separable 3x3 conv
#   with depth multiplier 2, dilations (1,1)..(3,6)) -> Conv 1x1 -> 8 logits per RE. Filters 64..256 x width
#   (width 0.5 = 32..128, because PyTorch here is CPU-only).
# Output: 8 bits per RE in 38.211 order (b0,b1 = quadrant, ...); only the first Qm are used (paper Fig. 4 masking).
#   Logit z > 0 means bit 1. Loss = binary cross-entropy on data REs only.
# Per run folder, the first 80% of slots train and the last 20% test.
# Result: uncoded BER of DeepRx vs OAI's own LLRs on the test slots, per channel / DMRS / MCS / SNR,
#   saved as model_rx.pt and rx_ber_vs_snr.png in this folder.
# =====================================================================================================
#
# DDM mode: DeepDeMod-NR, a DeepDeMod-style receiver (Ahmad, Agarwal, Darshi, Chakravarty, IEEE Access 2022) with the
#   SAME job and interface as DeepRx: it replaces channel estimation + equalization + demapping after the FFT.
# usage:  python3 train.py ddm [runs_dir] [epochs] [hidden] [R]
#         python3 train.py ddm ~/deepdemod_runs_2/grid4x 10 256,128,64,32 12
#   Same data, same 6-channel input, same 8 logits per RE, same loss, same 80/20 split as rx mode. The network is
#   DeepDeMod's kind: a plain fully connected funnel (Linear + ReLU; no conv over the grid, no BatchNorm, no skips),
#   run on EACH RE on its own (DeepDeMod: one MLP per bit, fed the K raw received samples of that bit). Like DeepDeMod
#   it gets no channel estimate, only RAW received values around the RE, and must find the channel itself:
#     Y(l,k)                                   the received RE (2 numbers)
#     Hr = Y * conj(Xp) at subcarriers k-R..k+R of the 2 DMRS symbols nearest to symbol l (0 at non-DMRS REs)
#     (l - DMRS symbol) / 14 for those 2 symbols      -> 2 + 2*2*(2R+1) + 2 inputs (104 for R = 12)
#   The hidden layers keep DeepDeMod's narrowing shape (40-20-7-5) but are widened to 256-128-64-32, because an RE
#   carries up to 8 bits (256QAM) instead of 1 BPSK bit. Saved as model_ddm.pt (arch "ddm"); model_rx.pt (DeepRx)
#   is scored on the same test slots for comparison. serve loads either file:
#   DDRX_MODEL=$PWD/model_ddm.pt python3 train.py serve <pipe_folder>
#
# SERVE mode: the DeepRx server for the UE (nr_dlsim or nr-uesoftmodem started with DEEPDEMOD_RX=<pipe_folder>).
# usage:  python3 train.py serve [pipe_folder]          default /tmp/deepdemod_ddm (this _2 copy; the DeepRx chain in
#         ~/deepdemod_tools keeps /tmp/deepdemod_rx). For the live UE use ./run_server.sh and ./run_ue.sh instead.
#   Creates the named pipes <pipe_folder>/req and /rsp, loads model_rx.pt (on the GPU if PyTorch has CUDA),
#   and for every slot the UE sends: runs DeepRx, converts to OAI LLRs (positive = bit 0) scaled to the same RMS
#   as OAI's own LLRs of that slot, and sends them back. Prints the time per slot every 200 slots.
#   Keeps running for the next UE / dlsim run; stop it with Ctrl-C.
if len(sys.argv) > 1 and sys.argv[1] in ("rx", "serve", "ddm"):
    from validate import grid_folders, load_grid_pairs, read_grid_record, NSYM
    arch = sys.argv[1]
    if arch in ("rx", "ddm"):
        # one or more data folders, comma-separated (ddm default: the first sweep + the MCS 9/16/27 sweep)
        runs = [os.path.abspath(os.path.expanduser(r_)) for r_ in (sys.argv[2] if len(sys.argv) > 2 else
                ("~/deepdemod_runs_2/grid4x,~/deepdemod_runs_2/grid4x_v2" if arch == "ddm" else "~/deepdemod_runs_2/grid4x")).split(",")]
        epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    if arch == "rx":
        width = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
    if arch == "ddm":
        hidden = [int(v) for v in (sys.argv[4] if len(sys.argv) > 4 else "256,128,64,32").split(",")]
        R = int(sys.argv[5]) if len(sys.argv) > 5 else 12
    torch.manual_seed(0); np.random.seed(0)
    torch.set_num_threads(os.cpu_count())
    here = os.path.dirname(os.path.abspath(__file__))
    NB = 8                                            # outputs per RE (up to 256QAM, paper Sec. III)

    def rx_input(r):
        """one slot -> network input [6,14,F] (float32) and targets [8,14,F] (int8, -1 = not used)"""
        assert r["nbrx"] == 1, "only 1 RX antenna handled"
        Y, P, M = r["Y"][0], r["P"], r["M"]
        dm = M == 2
        Yn = Y / np.sqrt(np.mean(np.abs(Y[dm]) ** 2))
        Pc = np.zeros_like(P)
        Pc[dm] = P[dm] / np.abs(P[dm])                # OAI stores conj(pilot): Pc = conj(Xp)
        Xp, Hr = np.conj(Pc), Yn * Pc
        z = np.stack([Yn.real, Yn.imag, Xp.real, Xp.imag, Hr.real, Hr.imag]).astype(np.float32)
        T = np.full((NB, NSYM * r["F"]), -1, np.int8)
        di = np.nonzero(M.reshape(-1) == 1)[0]        # data REs in LLR order
        if "bits" in r:
            T[:r["qm"], di] = r["bits"].reshape(-1, r["qm"]).T
        return z, T.reshape(NB, NSYM, r["F"]), di

    class SepConv(nn.Sequential):                     # depthwise 3x3 (x2 channels) + pointwise 1x1
        def __init__(s, cin, cout, dil):
            super().__init__(nn.Conv2d(cin, 2 * cin, 3, padding=dil, dilation=dil, groups=cin),
                             nn.Conv2d(2 * cin, cout, 1))

    class Block(nn.Module):                           # paper Fig. 3, pre-activation ResNet block
        def __init__(s, cin, cout, dil):
            super().__init__()
            s.f = nn.Sequential(nn.BatchNorm2d(cin), nn.ReLU(), SepConv(cin, cout, dil),
                                nn.BatchNorm2d(cout), nn.ReLU(), SepConv(cout, cout, dil))
            s.skip = nn.Identity() if cin == cout else nn.Conv2d(cin, cout, 1)
        def forward(s, x):
            return s.skip(x) + s.f(x)

    class DeepRx(nn.Module):
        TABLE = [(64, (1, 1)), (64, (1, 1)), (128, (2, 3)), (128, (2, 3)), (256, (2, 3)), (256, (3, 6)),
                 (256, (2, 3)), (128, (2, 3)), (128, (2, 3)), (64, (1, 1)), (64, (1, 1))]   # paper Table I
        def __init__(s, width):
            super().__init__()
            ch = [max(8, int(c * width)) for c, _ in s.TABLE]
            layers, cin = [nn.Conv2d(6, ch[0], 3, padding=1)], ch[0]
            for c, (_, dil) in zip(ch, s.TABLE):
                layers.append(Block(cin, c, dil)); cin = c
            layers += [nn.BatchNorm2d(cin), nn.ReLU(), nn.Conv2d(cin, NB, 1)]
            s.net = nn.Sequential(*layers)
        def forward(s, x):
            return s.net(x)

    class DDM(nn.Module):
        """DeepDeMod-NR: the same fully connected network for every RE (written as 1x1 convs = per-RE Linear layers)"""
        def __init__(s, hidden, R):
            super().__init__()
            s.R = R
            layers, cin = [], 2 + 2 * 2 * (2 * R + 1) + 2
            for h in hidden:
                layers += [nn.Conv2d(cin, h, 1), nn.ReLU()]; cin = h
            layers.append(nn.Conv2d(cin, NB, 1))
            s.mlp = nn.Sequential(*layers)
            s.register_buffer("lidx", torch.arange(NSYM, dtype=torch.float32), persistent=False)

        def features(s, x):
            """[B,6,14,F] (same input as DeepRx) -> per-RE input vectors [B,D,14,F]: Y, Hr windows, DMRS distances"""
            B, _, L, F = x.shape
            Yn, Hr = x[:, 0:2], x[:, 4:6]
            isd = (x[:, 2:4].abs().sum(1) > 0).any(-1)                     # [B,14] symbols that hold DMRS
            l = s.lidx
            dist = (l[:, None] - l[None, :]).abs()[None] + (~isd)[:, None, :].float() * 1e3
            v, idx = dist.topk(2, dim=-1, largest=False)                  # 2 nearest DMRS symbols per symbol
            idx = torch.where(v[..., 1:] >= 1e3, idx[..., :1], idx)       # only 1 DMRS symbol: use it twice
            dt = (l[None, :, None] - idx.float()) / NSYM                  # [B,14,2]
            g = idx[:, None, :, :, None].expand(B, 2, L, 2, F)
            Hs = Hr[:, :, :, None, :].expand(B, 2, L, 2, F).gather(2, g)  # Hs[b,c,l,j] = Hr[b,c,idx[b,l,j]]
            Hs = nn.functional.pad(Hs.permute(0, 1, 3, 2, 4).reshape(B, 4, L, F), (s.R, s.R))   # 0 outside the band
            win = torch.cat([Hs[..., o:o + F] for o in range(2 * s.R + 1)], 1)                  # subcarriers k-R..k+R
            return torch.cat([Yn, win, dt.permute(0, 2, 1)[..., None].expand(B, 2, L, F)], 1)

        def forward(s, x):
            return s.mlp(s.features(x))

    def build_net(ck):
        """network from a checkpoint dict (model_rx.pt = DeepRx, model_ddm.pt = DeepDeMod-NR)"""
        n = DDM(ck["hidden"], ck["R"]) if ck.get("arch", "rx") == "ddm" else DeepRx(ck["width"])
        if "state" in ck:
            n.load_state_dict(ck["state"])
        return n

    def describe(ck):
        return (f"DeepDeMod-NR MLP {ck['hidden']} R={ck['R']}" if ck.get("arch", "rx") == "ddm"
                else f"DeepRx width {ck['width']}")

    # ---------- SERVE mode ----------
    if sys.argv[1] == "serve":
        # this _2 copy: own default pipes, never the DeepRx chain's /tmp/deepdemod_rx
        pipe = os.path.abspath(os.path.expanduser(sys.argv[2] if len(sys.argv) > 2 else "/tmp/deepdemod_ddm"))
        os.makedirs(pipe, exist_ok=True)
        # 'serve <folder> N': N worker processes, worker i on pipes req<i>/rsp<i> (UE: DEEPDEMOD_RX_PIPES=N), so the
        # UE's DL threads never wait for each other; N = 1 (default): pipes req/rsp as before
        workers = int(sys.argv[3]) if len(sys.argv) > 3 else 1
        widx = os.environ.get("DDRX_PIPE_INDEX")
        model_file = os.path.abspath(os.environ.get("DDRX_MODEL", f"{here}/model_rx.pt"))
        if widx is None:                              # main server process (workers are its children): ONE server per
            import fcntl                              # pipe folder, else the UE's slots would go to two models at random
            lockf = open(f"{pipe}/server.lock", "a+")
            try:
                fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)   # released automatically when this process ends
            except BlockingIOError:
                lockf.seek(0)
                print(f"ERROR: another server is already running on {pipe}: {lockf.read().strip()}\n"
                      f"       stop it first (Ctrl-C in its terminal), then start this one again.", flush=True)
                sys.exit(1)
            lockf.seek(0); lockf.truncate()
            lockf.write(f"pid {os.getpid()}, model {model_file}\n"); lockf.flush()
        if workers > 1 and widx is None:
            import subprocess
            procs = [subprocess.Popen([sys.executable, "-u", os.path.abspath(__file__), "serve", pipe, "1"],
                                      env=dict(os.environ, DDRX_PIPE_INDEX=str(i))) for i in range(workers)]
            try:
                for p_ in procs:
                    p_.wait()
            except KeyboardInterrupt:                 # Ctrl-C reaches the workers too; wait for them to stop
                for p_ in procs:
                    p_.wait()
            sys.exit(0)
        sfx = widx if widx is not None else ""
        tag = f"[worker {widx}] " if widx is not None else ""
        req, rsp = f"{pipe}/req{sfx}", f"{pipe}/rsp{sfx}"
        for p_ in (req, rsp):
            if not os.path.exists(p_):
                os.mkfifo(p_)
            os.chmod(p_, 0o666)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        torch.set_num_threads(2)                      # leave the CPU cores to the real-time UE
        torch.backends.cudnn.benchmark = True         # pick the fastest conv kernels for our fixed grid shape
        ck = torch.load(model_file, map_location="cpu")  # DDRX_MODEL: other model file
        net = build_net(ck)
        net.eval().to(dev)

        # fast path for real time. Per slot: the record (raw bytes) goes to the GPU in ONE copy, ONE CUDA graph per grid
        # width does input prep + network, the logits of the first Qm bits come back in ONE copy, and the data REs are
        # picked on the CPU with numpy (no GPU stall). At startup the trained network is also re-arranged in exactly
        # equivalent ways (fewer GPU steps); each is checked against the original and the fastest one is used.
        from validate import _read_exact, GRID_MAGIC
        cuda = dev == "cuda"
        pin = torch.empty(1 << 21, dtype=torch.uint8, pin_memory=cuda)   # staging buffer CPU -> GPU (2 MB)
        pin_np = pin.numpy()
        gbuf = torch.zeros(1 << 21, dtype=torch.uint8, device=dev)     # fixed GPU address = input of the graphs
        opin = torch.empty(NB * NSYM * 288, dtype=torch.float32, pin_memory=cuda)   # logits GPU -> CPU
        opin_np = opin.numpy()

        def read_raw(f):
            """one grid record from the pipe as raw bytes: (F, qm, nbrx, n, body), None when the UE closed the pipe"""
            h = _read_exact(f, 64)
            if h is None:
                return None
            hdr = np.frombuffer(h, np.int32)
            assert hdr[0] == GRID_MAGIC, "bad grid record"
            F, qm, nbrx, n = int(hdr[5]), int(hdr[11]), int(hdr[12]), int(hdr[13])
            body = _read_exact(f, 4 * nbrx * NSYM * F + 5 * NSYM * F + 2 * n)
            return None if body is None else (F, qm, nbrx, n, body)

        def offs(F, nbrx):                            # byte offsets in a record body: pilots, mask, OAI LLRs
            o1 = 4 * nbrx * NSYM * F
            return o1, o1 + 4 * NSYM * F, o1 + 5 * NSYM * F

        def stage(body):                              # record -> gbuf (one copy)
            L = len(body)
            pin_np[:L] = np.frombuffer(body, np.uint8)
            gbuf[:L].copy_(pin[:L], non_blocking=True)

        def i16(a, b):                                # bytes a..b of gbuf, int16 -> float
            return gbuf[a:b].view(torch.int16).float()

        def gpu_input(F, nbrx):
            """same maths as rx_input(), on the GPU, from the record in gbuf: [1,6,14,F] = Yn, Xp, Hr (real/imag)"""
            o1, o2, _ = offs(F, nbrx)
            Y = i16(0, 4 * NSYM * F).view(NSYM, F, 2)  # RX antenna 0
            P = i16(o1, o2).view(NSYM, F, 2)
            dmf = (gbuf[o2:o2 + NSYM * F].view(NSYM, F) == 2).float()
            yr, yi = Y[..., 0], Y[..., 1]
            s = torch.rsqrt((((yr * yr + yi * yi) * dmf).sum() / dmf.sum().clamp_min(1)).clamp_min(1e-12))  # 1/RMS(DMRS)
            yr, yi = yr * s, yi * s
            pa = torch.rsqrt((P[..., 0] ** 2 + P[..., 1] ** 2).clamp_min(1e-24)) * dmf
            pr, pi = P[..., 0] * pa, P[..., 1] * pa   # = conj(Xp) (OAI conj form) at the DMRS, 0 elsewhere
            return torch.stack([yr, yi, pr, -pi, yr * pr - yi * pi, yr * pi + yi * pr])[None]

        LLR_SCALE = float(os.environ.get("DDRX_LLR_SCALE", "0"))

        def cpu_output(so, F, qm, nbrx, n, body):
            """logits of the data REs in LLR order -> int16 OAI LLRs (positive = bit 0), same RMS as OAI's LLRs"""
            m = qm * NSYM * F
            opin[:m].copy_(so[0, :qm].reshape(-1), non_blocking=True)
            sync()
            _, o2, o3 = offs(F, nbrx)
            di = np.flatnonzero(np.frombuffer(body, np.uint8, NSYM * F, o2) == 1)   # data REs in LLR order
            z = opin_np[:m].reshape(qm, -1)[:, di].T.reshape(-1)                      # > 0 means bit 1
            if LLR_SCALE > 0:                         # DDRX_LLR_SCALE=<c>: fixed scale, int LLR = c x logit (nats)
                k = LLR_SCALE
            else:                                     # default: same RMS as OAI's own LLRs of this slot
                oai = np.frombuffer(body, np.int16, n, o3).astype(np.float32)
                k = np.sqrt(np.mean(oai ** 2)) / (np.sqrt(np.mean(z ** 2)) + 1e-9)
            return np.clip(np.round(-z * k), -32768, 32767).astype(np.int16)

        def sync():
            if cuda:
                torch.cuda.synchronize()

        # ---- exact re-arrangements of the trained network (same maths, fewer / bigger GPU steps) ----
        def fold_bn(conv, bn):                        # conv followed by an eval-mode BatchNorm -> one conv
            g = bn.weight / torch.sqrt(bn.running_var + bn.eps)
            c = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size, padding=conv.padding,
                          dilation=conv.dilation, groups=conv.groups).to(dev)
            c.weight.data.copy_(conv.weight * g.view(-1, 1, 1, 1))
            c.bias.data.copy_((conv.bias - bn.running_mean) * g + bn.bias)
            return c

        def merge_sep(sep):                           # depthwise 3x3 (x2) then pointwise 1x1 -> one dense 3x3 conv
            dw, pw = sep[0], sep[1]
            cin, cout = dw.in_channels, pw.out_channels
            m = dw.out_channels // cin
            Wp = pw.weight.reshape(cout, cin, m)
            c = nn.Conv2d(cin, cout, 3, padding=dw.padding, dilation=dw.dilation).to(dev)
            c.weight.data.copy_(torch.einsum("ocj,cjhw->ochw", Wp, dw.weight.reshape(cin, m, 3, 3)))
            c.bias.data.copy_(pw.bias + Wp.reshape(cout, -1) @ dw.bias)
            return c

        class FastBlock(nn.Module):                   # same as Block: skip(x) + Sep2(ReLU(BN2(Sep1(ReLU(BN1(x))))))
            def __init__(s, b, dense):
                super().__init__()
                f = b.f
                s.bn, s.skip = f[0], b.skip
                if dense:
                    s.c1, s.c2 = fold_bn(merge_sep(f[2]), f[3]), merge_sep(f[5])
                else:
                    s.c1, s.c2 = nn.Sequential(f[2][0], fold_bn(f[2][1], f[3])), f[5]
            def forward(s, x):
                return s.skip(x) + s.c2(torch.relu(s.c1(torch.relu(s.bn(x)))))

        def fast_net(dense):
            L = list(net.net)
            return nn.Sequential(L[0], *[FastBlock(b, dense) for b in L[1:-3]], *L[-3:]).eval().to(dev)

        graphs = {}                                   # one CUDA graph per (network variant, grid width)
        def run_graph(model, F, nbrx):
            """input prep + network for the record in gbuf -> logits [1,NB,14,F] (a fixed tensor, valid until next call)"""
            if not cuda:
                return model(gpu_input(F, nbrx))
            key = (id(model), F, nbrx)
            g = graphs.get(key)
            if g is None:                             # record all GPU steps once, then replay them with one call
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(3):
                        model(gpu_input(F, nbrx))
                torch.cuda.current_stream().wait_stream(s)
                cg = torch.cuda.CUDAGraph()
                with torch.cuda.graph(cg):
                    so = model(gpu_input(F, nbrx))
                g = graphs[key] = (cg, so)
            g[0].replay()
            return g[1]

        rng = np.random.default_rng(0)
        def dummy_body(F, qm):                        # a valid-looking record (one DMRS symbol, type 1)
            M = np.ones((NSYM, F), np.uint8)
            M[:2] = 0
            M[2, ::2] = 2
            M[2, 1::2] = 3
            P16 = np.zeros((NSYM, F, 2), np.int16)
            P16[..., 0] = 23170
            n = int((M == 1).sum()) * qm
            return (rng.integers(-2000, 2000, (1, NSYM, F, 2), dtype=np.int16).tobytes() + P16.tobytes() + M.tobytes()
                    + rng.integers(-500, 500, n, dtype=np.int16).tobytes()), n

        with torch.no_grad():
            tw = time.perf_counter()
            body, _ = dummy_body(288, 2)
            stage(body)
            ref = run_graph(net, 288, 1).clone()
            cands = [("as trained", lambda: net)]
            if ck.get("arch", "rx") == "rx":          # the re-arrangements below only exist for DeepRx's conv blocks
                cands += [("BN folded", lambda: fast_net(False)), ("dense 3x3", lambda: fast_net(True))]
            if ck.get("arch", "rx") == "rx" and cuda and os.environ.get("DDRX_COMPILE", "0") == "1":   # DDRX_COMPILE=1: also try torch.compile (measured: no gain here, slow start)
                cands += [("BN folded + compile", lambda: torch.compile(fast_net(False), dynamic=True)),
                          ("dense 3x3 + compile", lambda: torch.compile(fast_net(True), dynamic=True))]
            best, res = None, []
            for name, make in cands:
                try:
                    model = make()
                    so = run_graph(model, 288, 1)
                    sync()
                    err = ((so - ref).pow(2).mean().sqrt() / (ref.pow(2).mean().sqrt() + 1e-9)).item()   # relative RMS, 0 = identical
                    t = time.perf_counter()
                    for _ in range(50):
                        run_graph(model, 288, 1)
                    sync()
                    ms = (time.perf_counter() - t) / 50 * 1e3
                except Exception as e:                # e.g. torch.compile not working here: just skip that variant
                    res.append(f"{name}: failed ({type(e).__name__})")
                    continue
                ok = err < 0.01
                res.append(f"{name} {ms:.2f} ms" + ("" if ok else f" (output differs {err:.3f}, not used)"))
                if ok and (best is None or ms < best[2]):
                    best = (name, model, ms)
            fast = best[1]
            graphs = {k: v for k, v in graphs.items() if k[0] == id(fast)}
            print(f"{tag}DeepRx server: network variants (GPU prep + network, 24 PRB): " + " | ".join(res)
                  + f"  -> using '{best[0]}'", flush=True)
            # over the air the first slots (attach) can be any size: run the WHOLE chain (copy in, prep + network,
            # output) once for every grid width 1..24 PRBs now, so no live slot ever pays a first-time cost (graph
            # capture, kernel loading, cuDNN tuning ~100-200 ms, which made the UE miss its deadline and crash)
            for nprb in range(1, 25):
                for qm in (2, 4, 6, 8):
                    body, n = dummy_body(12 * nprb, qm)
                    stage(body)
                    cpu_output(run_graph(fast, 12 * nprb, 1), 12 * nprb, qm, 1, n, body)
                sync()
            print(f"{tag}DeepRx server: warm-up of all grid sizes 1..24 PRBs done in {time.perf_counter() - tw:.1f} s", flush=True)
        print(f"{tag}DeepRx server: model {describe(ck)} on {dev.upper()}"
              f"{' (' + torch.cuda.get_device_name(0) + ')' if cuda else ''}"
              f"{', CUDA graph' if cuda else ''}, pipes {pipe}/req,rsp", flush=True)
        n_slot, t_sum, t_max, n_over = 0, np.zeros(4), 0.0, 0   # t_sum = copy in, GPU, output, total (ms)
        prbs = {}
        while True:
            print(tag + "waiting for the UE (start nr_dlsim / nr-uesoftmodem with DEEPDEMOD_RX=" + pipe + ") ...", flush=True)
            with open(req, "rb") as fi, open(rsp, "wb") as fo:   # same open order as the UE: req, then rsp
                print(tag + "UE connected", flush=True)
                while (r := read_raw(fi)) is not None:
                    F, qm, nbrx, n, body = r
                    t0 = time.perf_counter()
                    with torch.no_grad():
                        stage(body)
                        t1 = time.perf_counter()
                        so = run_graph(fast, F, nbrx)
                        sync(); t2 = time.perf_counter()
                        llr = cpu_output(so, F, qm, nbrx, n, body)
                    fo.write(llr.tobytes()); fo.flush()
                    t3 = time.perf_counter()
                    dt = np.array([t1 - t0, t2 - t1, t3 - t2, t3 - t0]) * 1e3
                    n_slot += 1; t_sum += dt; t_max = max(t_max, dt[3]); n_over += dt[3] > 1.0
                    nprb = F // 12
                    prbs[nprb] = prbs.get(nprb, 0) + 1
                    if n_slot % 200 == 0:
                        a = t_sum / n_slot
                        print(f"{tag}slots {n_slot}: DeepRx time per slot avg {a[3]:.2f} ms (copy in {a[0]:.2f}, GPU prep+network "
                              f"{a[1]:.2f}, output {a[2]:.2f}), max {t_max:.2f} ms, over 1 ms: {n_over} | PRBs per slot: "
                              + ", ".join(f"{k_}:{v}" for k_, v in sorted(prbs.items())), flush=True)
            print(f"{tag}UE disconnected after {n_slot} slots in total", flush=True)

    # ---------- load ----------
    folders = [f_ for r_ in runs for f_ in grid_folders(r_)]
    assert folders, f"no run folders with grid.bin in {runs} (run ./gen_sweep.sh grid first)"
    Ztr, Ttr, test = [], [], []
    t0 = time.time()
    for d in folders:
        p = load_grid_pairs(d)
        if not p:
            continue
        m = re.search(r"(\w+)_dmrs(\d)_mcs(\d+)_snr(-?\d+)", os.path.basename(d))
        key = (m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))) if m else (os.path.basename(d), 0, 0, 0)
        cut = int(0.8 * len(p))
        for r in p[:cut]:
            z, T, _ = rx_input(r); Ztr.append(z); Ttr.append(T)
        test.append((key, p[cut:]))
    Ztr, Ttr = torch.tensor(np.stack(Ztr)), torch.tensor(np.stack(Ttr))
    print(f"train slots {len(Ztr):,}  test groups {len(test)}  grid {tuple(Ztr.shape[1:])}  ({time.time() - t0:.0f}s to load)")

    # ---------- model ----------
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    meta = dict(arch="ddm", hidden=hidden, R=R) if arch == "ddm" else dict(arch="rx", width=width)
    net = build_net(meta).to(dev)
    print(f"{describe(meta)}: trainable parameters {sum(q.numel() for q in net.parameters()):,}  device {dev}")
    ref = None                                        # DeepRx, scored on the same test slots as the DDM network
    if arch == "ddm" and os.path.exists(f"{here}/model_rx.pt"):
        ref = build_net(torch.load(f"{here}/model_rx.pt", map_location="cpu")).to(dev).eval()
    BS = 16
    steps = epochs * ((len(Ztr) + BS - 1) // BS)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    warm = min(300, steps // 10 + 1)                  # linear warm-up, then linear decay to 0 (paper Sec. V)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min((i + 1) / warm, max(0.0, (steps - i) / (steps - warm + 1))))

    # ---------- train ----------
    t0 = time.time()
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Ztr))
        tot = nb = 0.0
        for i in range(0, len(perm), BS):
            b = perm[i:i + BS]
            T = Ttr[b].to(dev).float()
            used = T >= 0
            if arch == "ddm":   # every RE weighs the same whatever its Qm: per-bit weighting let 64QAM outweigh QPSK
                w = used.float() / used.float().sum(1, keepdim=True).clamp(min=1)   # (QPSK hard decisions were then
                l_ = nn.functional.binary_cross_entropy_with_logits(net(Ztr[b].to(dev)), T.clamp(min=0), reduction="none")
                loss = (l_ * w).sum() / w.sum()                                    #  worse than OAI's in fading)
            else:
                loss = nn.functional.binary_cross_entropy_with_logits(net(Ztr[b].to(dev))[used], T[used])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item(); nb += 1
        print(f"epoch {ep + 1:2d}/{epochs}  train loss {tot / nb:.5f}   ({time.time() - t0:.0f}s)", flush=True)

    # save first, so a problem in the evaluation below can never lose a finished training
    torch.save({"state": net.state_dict(), "NB": NB, **meta}, f"{here}/model_{arch}.pt")
    print(f"saved model: {here}/model_{arch}.pt", flush=True)

    # ---------- evaluate: uncoded BER, DeepRx vs OAI, on the test slots ----------
    net.eval()
    rows = []
    with torch.no_grad():
        for key, p in sorted(test, key=lambda t: t[0]):   # by run name only (the same name can be in 2 data folders)
            e_rx = e_oai = e_ref = n = 0
            for r in p:
                z, T, di = rx_input(r)
                zt = torch.tensor(z)[None].to(dev)
                hard = lambda m: (m(zt)[0].reshape(NB, -1)[:r["qm"], di].T.reshape(-1).cpu().numpy() > 0).astype(np.uint8)
                e_rx += int((hard(net) != r["bits"]).sum())
                if ref is not None:
                    e_ref += int((hard(ref) != r["bits"]).sum())
                e_oai += int(((r["llr"] < 0).astype(np.uint8) != r["bits"]).sum())
                n += len(r["bits"])
            if n:
                rows.append((key, n, e_oai / n, e_rx / n, e_ref / n if ref is not None else float("nan")))
    name = "DeepDeMod" if arch == "ddm" else "DeepRx"
    print(f"\n{'channel':>8}{'DMRS':>5}{'MCS':>5}{'SNR':>5}{'test bits':>12}{'BER OAI':>11}{'BER ' + name:>15}"
          + (f"{'BER DeepRx':>12}" if ref is not None else ""))
    for (c, nd, mcs, snr), n, bo, br, bd in rows:
        print(f"{c:>8}{nd:>5}{mcs:>5}{snr:>5}{n:>12,}{bo:>11.5f}{br:>15.5f}" + (f"{bd:>12.5f}" if ref is not None else "")
              + (f"   <- {name} better than OAI" if br < bo else ""))
    tn = sum(r_[1] for r_ in rows)
    print(f"{'all':>8}{'':>5}{'':>5}{'':>5}{tn:>12,}{sum(r_[1] * r_[2] for r_ in rows) / tn:>11.5f}"
          f"{sum(r_[1] * r_[3] for r_ in rows) / tn:>15.5f}"
          + (f"{sum(r_[1] * r_[4] for r_ in rows) / tn:>12.5f}" if ref is not None else ""))

    # ---------- save ----------
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        mcss = sorted({k[2] for k, *_ in rows})
        fig, axs = plt.subplots(1, len(mcss), figsize=(5 * len(mcss), 4), squeeze=False)
        for ax, mcs in zip(axs[0], mcss):
            for ci, c in enumerate(sorted({k[0] for k, *_ in rows})):
                for nd, mk in ((1, "o"), (2, "s")):
                    sel = sorted((k[3], bo, br, bd) for k, n, bo, br, bd in rows if k[0] == c and k[1] == nd and k[2] == mcs)
                    if not sel:
                        continue
                    s_, bo_, br_, bd_ = zip(*sel)
                    ax.semilogy(s_, np.maximum(bo_, 1e-6), mk + "-", color=f"C{ci}", label=f"OAI {c} {nd}DMRS")
                    ax.semilogy(s_, np.maximum(br_, 1e-6), mk + "--", color=f"C{ci}", mfc="none", label=f"{name} {c} {nd}DMRS")
                    if ref is not None:
                        ax.semilogy(s_, np.maximum(bd_, 1e-6), mk + ":", color=f"C{ci}", alpha=.5, label=f"DeepRx {c} {nd}DMRS")
            ax.set_title(f"MCS {mcs}"); ax.set_xlabel("SNR (dlsim -s, dB)"); ax.set_ylabel("uncoded BER")
            ax.grid(True, which="both", alpha=.3)
        axs[0][0].legend(fontsize=6)
        fig.tight_layout(); fig.savefig(f"{here}/{arch}_ber_vs_snr.png", dpi=120)
        print(f"\nsaved: {here}/model_{arch}.pt  {arch}_ber_vs_snr.png")
    except Exception as e:
        print("plot skipped:", e)
    sys.exit(0)

runs =os.path.abspath(os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/deepdemod_runs_2/qpsk"))
epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 15
torch.manual_seed(0); np.random.seed(0)

# ---------- 1. load ----------
folders = sorted(glob.glob(f"{runs}/snr_*/deepdemod_dataset"),
                 key=lambda p: float(re.search(r"snr_(-?[\d.]+)", p).group(1)))
assert folders, f"no snr_* folders in {runs}"
Xtr, Ytr, test = [], [], {}
for d in folders:
    snr = float(re.search(r"snr_(-?[\d.]+)", d).group(1))
    rx = np.fromfile(f"{d}/rxdataF_comp.bin", np.int16).reshape(-1, 2).astype(np.float32)
    y = np.fromfile(f"{d}/scrambled_bits.bin", np.uint8).reshape(-1, 2).astype(np.float32)
    assert len(rx) == len(y), f"{d}: rx/label count mismatch, run validate.py first"
    cut = int(0.8 * len(rx))                      # contiguous split = whole slots stay together
    Xtr.append(rx[:cut]); Ytr.append(y[:cut])
    test[snr] = (rx[cut:], y[cut:])
Xtr, Ytr = np.concatenate(Xtr), np.concatenate(Ytr)
print(f"train symbols: {len(Xtr):,}   SNR points: {sorted(test)}")

# ONE fixed input scale. The C implementation must divide by the same number.
S = float(np.sqrt((Xtr ** 2).mean()))
print(f"input scale S = {S:.3f}  (inputs are divided by this)")
Xt, Yt = torch.tensor(Xtr / S), torch.tensor(Ytr)

# ---------- 2. model ----------
net = nn.Sequential(
    nn.Linear(2, 40), nn.ReLU(),
    nn.Linear(40, 20), nn.ReLU(),
    nn.Linear(20, 7), nn.ReLU(),
    nn.Linear(7, 5), nn.ReLU(),
    nn.Linear(5, 2))                                # 2 outputs = logits for bit0, bit1 (1 = bit is 1)
print("trainable parameters:", sum(p.numel() for p in net.parameters()))
opt = torch.optim.Adam(net.parameters(), lr=3e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
lossf = nn.BCEWithLogitsLoss()

# ---------- 3. train ----------
BS = 8192
t0 = time.time()
for ep in range(epochs):
    perm = torch.randperm(len(Xt))
    tot = 0.0
    for i in range(0, len(perm), BS):
        b = perm[i:i + BS]
        opt.zero_grad()
        loss = lossf(net(Xt[b]), Yt[b])
        loss.backward(); opt.step()
        tot += loss.item() * len(b)
    sched.step()
    print(f"epoch {ep + 1:2d}/{epochs}  train loss {tot / len(perm):.5f}   ({time.time() - t0:.0f}s)")

# ---------- 4. evaluate ----------
print(f"\n{'SNR dB':>7}{'test bits':>12}{'BER OAI rule':>15}{'BER DNN':>12}{'DNN-OAI errors':>16}")
snrs, b_rule, b_dnn = [], [], []
with torch.no_grad():
    for snr in sorted(test):
        rx, y = test[snr]
        pred = (net(torch.tensor(rx / S)) > 0).numpy().astype(np.float32)
        rule = (rx < 0).astype(np.float32)
        e_dnn, e_rule = int((pred != y).sum()), int((rule != y).sum())
        n = y.size
        print(f"{snr:>7.0f}{n:>12,}{e_rule / n:>15.5f}{e_dnn / n:>12.5f}{e_dnn - e_rule:>+16d}")
        snrs.append(snr); b_rule.append(max(e_rule, 1) / n); b_dnn.append(max(e_dnn, 1) / n)

# ---------- 5. save ----------
here = os.path.dirname(os.path.abspath(__file__))
torch.save({"state": net.state_dict(), "S": S}, f"{here}/model.pt")
params = {f"w{i}": m.weight.detach().numpy() for i, m in enumerate([l for l in net if isinstance(l, nn.Linear)])}
params.update({f"b{i}": m.bias.detach().numpy() for i, m in enumerate([l for l in net if isinstance(l, nn.Linear)])})
np.savez(f"{here}/model.npz", S=S, **params)
try:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(6, 4))
    plt.semilogy(snrs, b_rule, "o-", label="OAI rule (sign of I,Q)")
    plt.semilogy(snrs, b_dnn, "x--", label="DNN")
    plt.xlabel("SNR (dB)"); plt.ylabel("test BER"); plt.grid(True, which="both", alpha=.3); plt.legend()
    plt.title("QPSK demapper, simulated AWGN"); plt.tight_layout()
    plt.savefig(f"{here}/ber_vs_snr.png", dpi=120)
    print(f"\nsaved: {here}/model.pt  model.npz  ber_vs_snr.png")
except Exception as e:
    print("plot skipped:", e)

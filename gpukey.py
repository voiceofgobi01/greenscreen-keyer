"""gpukey: the green-screen key on the GPU (NVIDIA CUDA or Apple MPS), added 10 Nov 2026 after a job where glasses keyed see-through.

Same method as keycore (clean plate, colour-difference key, guided refinement, AI hybrid, unmix, skin-calibrated despill,
bleed), plus four fixes for glasses, dark frames and glossy hinges:
  - local plate: the screen colour right behind the person is re-measured on every frame from visible screen nearby,
    with dark pixels (Y < dark_ratio x screen) never counted as screen;
  - luma floor: a pixel darker than the screen behind it cannot be pure screen, so alpha >= 1 - Y(I)/Y(S), remapped
    lb_lo..lb_hi. Thick dark glasses frames stay solid even where 4:2:0 chroma smears green into them;
  - small-hole fill: enclosed holes up to hole_max px (at 2160 wide) are filled where the AI matte says person;
  - whole-hinge fill: a small enclosed hole is filled whole when the AI averages above hole_mean_ai over it (a glossy
    hinge or temple arm mirroring the screen). Real gaps (between fingers, a lens seen past the face) read near 0.
Float maths on the GPU; morphology and connected components on the CPU (uint8, exact cv2 behaviour).
About 2.6 to 2.9 fps on vertical 4K on the M4 (about 3x the CPU chunks). Runs on NVIDIA (CUDA) or the Apple GPU (MPS). Called by gsfix.py; not run on its own."""
import sys, json, threading, queue, subprocess, time
from pathlib import Path
import numpy as np, cv2, torch
import torch.nn.functional as Fn
from vio import Clip, TAGS, TO709

def pick_device():
    """NVIDIA (CUDA) on Windows/Linux, Apple GPU (MPS) on a Mac, else CPU. GSFIX_DEVICE=cpu|cuda|mps forces one."""
    import os
    want = os.environ.get("GSFIX_DEVICE", "").strip().lower()
    if want: return torch.device(want)
    if torch.cuda.is_available(): return torch.device("cuda")
    if torch.backends.mps.is_available(): return torch.device("mps")
    return torch.device("cpu")

def device_name(d):
    if d.type == "cuda": return f"cuda ({torch.cuda.get_device_name(0)})"
    return {"mps": "mps (Apple GPU)", "cpu": "cpu (slow: no GPU found)"}.get(d.type, d.type)

dev = pick_device()
PLUS = dict(plate_px=64, hole_ai=0.5, hole_mean_ai=0.35, lb_lo=0.25, lb_hi=0.80, dark_ratio=0.55, hole_max=6000)
LUMA = torch.tensor([0.2126, 0.7152, 0.0722], device=dev).view(3, 1, 1)

def ell(r): return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)

_gk = {}
def gkern(k, sigma=0.0):
    if (k, sigma) not in _gk:  # cv2's own kernel, so results match cv2.GaussianBlur
        _gk[(k, sigma)] = torch.from_numpy(cv2.getGaussianKernel(k, sigma).astype(np.float32).ravel()).to(dev)
    return _gk[(k, sigma)]

def blur(x, k, sigma=0.0):
    """Separable gaussian on (C,H,W), reflect-101 border (cv2 default)."""
    g = gkern(k, sigma); C = x.shape[0]; p = k // 2
    y = Fn.pad(x[None], (p, p, p, p), mode="reflect")
    y = Fn.conv2d(y, g.view(1, 1, 1, k).expand(C, 1, 1, k).contiguous(), groups=C)
    y = Fn.conv2d(y, g.view(1, 1, k, 1).expand(C, 1, k, 1).contiguous(), groups=C)
    return y[0]

def blur_sigma(x, sigma):
    return blur(x, int(round(sigma * 8 + 1)) | 1, sigma)  # cv2 ksize rule for float images

def box(x, k):
    p = k // 2
    return Fn.avg_pool2d(Fn.pad(x[None], (p, p, p, p), mode="reflect"), k, stride=1)[0]

def area(x, hw):
    """cv2 INTER_AREA downscale. MPS only pools whole blocks, so: block-average (ceil), then resize to the exact size."""
    H, W = x.shape[-2:]; s = max(1, min(H // hw[0], W // hw[1]))
    y = Fn.avg_pool2d(x[None], s, s, ceil_mode=True)
    if tuple(y.shape[-2:]) != tuple(hw): y = Fn.interpolate(y, size=hw, mode="bilinear", align_corners=False)
    return y[0]
def up(x, hw, mode="bilinear"):
    return Fn.interpolate(x[None], size=hw, mode=mode, **({"align_corners": False} if mode == "bilinear" else {}))[0]
def luma(x): return (x * LUMA).sum(0)
def diff(x): return x[1] - torch.maximum(x[0], x[2])

def dilate_big(m, r, f=4):
    """Disk dilation of a bool (H,W) GPU mask, done on the CPU at 1/f resolution (a slightly generous zone)."""
    H, W = m.shape
    s = Fn.max_pool2d(m[None, None].float(), f, f, ceil_mode=True)[0, 0]
    s = cv2.dilate((s.cpu().numpy() > 0).astype(np.uint8), ell(max(1, round(r / f))))
    t = torch.from_numpy(s).to(dev).float()[None, None]
    return Fn.interpolate(t, size=(s.shape[0] * f, s.shape[1] * f), mode="nearest")[0, 0, :H, :W] > 0

class GKey:
    def __init__(self, Sg, P):
        self.P = P; self.Q = dict(PLUS); self.Q.update({k: v for k, v in P.items() if k in PLUS})
        self.Sg = torch.from_numpy(np.ascontiguousarray(Sg.transpose(2, 0, 1))).to(dev)
        self.YSg = luma(self.Sg)
        self.Sg8 = area(self.Sg, (Sg.shape[0] // 8, Sg.shape[1] // 8))
        self.H, self.W = Sg.shape[:2]
        sc = self.W / 2160.0
        self.hole_max = int(self.Q["hole_max"] * sc * sc)
        self.plate_px = max(8, int(round(self.Q["plate_px"] * sc)))

    def local_plate(self, I, ai, dark):
        H, W = self.H, self.W
        near = dilate_big((ai > 0.01) | dark, self.plate_px)
        vis = (~near).float()[None]
        h8 = (H // 8, W // 8); fill = self.Sg8
        for s in (32, 8):
            sz = (H // s, W // s)
            ws = area(vis, sz); fs = area(I * vis, sz)
            k = max(3, int(256 / s) | 1)
            num = blur(fs, k); den = blur(ws, k)
            est = num / den.clamp(min=1e-4); ok = ((den - 0.02) / 0.08).clamp(0, 1)
            if s != 8: est, ok = up(est, h8), up(ok, h8)
            fill = est * ok + fill * (1 - ok)
        return torch.where(near[None], up(fill, (H, W)), I)

    def key_alpha(self, I, S, Y):
        P = self.P
        raw = 1.0 - diff(I) / diff(S).clamp(min=0.08)
        a = ((raw - P["clip_black"]) / (P["clip_white"] - P["clip_black"])).clamp(0, 1)
        k = 2 * P["guide_r"] + 1
        m = box(torch.stack([Y, a, Y * a, Y * Y]), k)
        A = (m[2] - m[0] * m[1]) / (m[3] - m[0] * m[0] + P["guide_eps"]); B = m[1] - A * m[0]
        ab = box(torch.stack([A, B]), k)
        return (ab[0] * Y + ab[1]).clamp(0, 1)

    def hybrid(self, a, ai, ai_np):
        P = self.P
        core = cv2.erode((ai_np > 0.98).astype(np.uint8), ell(P["core_erode"]))
        core_t = torch.from_numpy(core).to(dev).float()[None]
        a = torch.maximum(a, blur_sigma(core_t, 2)[0] * (ai > 0.5).float())
        near = dilate_big(ai > 0.02, P["band_px"])
        m = (a > 0.02)
        n, lab, st, _ = cv2.connectedComponentsWithStats(m.to(torch.uint8).cpu().numpy(), connectivity=8)
        if n > 1:
            small = st[:, cv2.CC_STAT_AREA] < P["speck_px"]; small[0] = False
            if small.any():
                near_np = near.cpu().numpy()
                touch = np.zeros(n, bool); touch[np.unique(lab[near_np])] = True
                kill = small & ~touch
                if kill.any():
                    km = torch.from_numpy(kill[lab].astype(np.uint8)).to(dev) > 0
                    a = torch.where(km, torch.zeros_like(a), a)
        return a.clamp(0, 1)

    def fill_holes(self, a, ai, ai_np):
        solid = (a > 0.5).to(torch.uint8).cpu().numpy()
        n, lab, st, _ = cv2.connectedComponentsWithStats(1 - solid, connectivity=4)
        if n <= 1: return a
        border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
        ok = np.ones(n, bool); ok[border] = False; ok[0] = False
        ok &= st[:, cv2.CC_STAT_AREA] <= self.hole_max
        if not ok.any(): return a
        # a small enclosed hole is filled whole when the AI leans 'person' over it on average (glossy hinge or temple arm
        # mirroring the green screen); otherwise only where the AI is sure (> hole_ai). Real gaps (fingers) read ~0 to the AI.
        sel = np.flatnonzero(ok)
        hole_lab = np.where(np.isin(lab, sel), lab, 0)
        mean_ai = np.bincount(hole_lab.ravel(), weights=ai_np.ravel(), minlength=n) / np.maximum(st[:, cv2.CC_STAT_AREA], 1)
        whole = ok & (mean_ai > self.Q["hole_mean_ai"])
        hole = hole_lab > 0
        mw = whole[hole_lab]
        if mw.any():  # grow to the whole not-quite-solid patch it sits in (partly keyed bits inside a hinge), still enclosed
            ns = (a < 0.98).to(torch.uint8).cpu().numpy()
            n2, lab2, st2, _ = cv2.connectedComponentsWithStats(ns, connectivity=4)
            b2 = np.unique(np.concatenate([lab2[0], lab2[-1], lab2[:, 0], lab2[:, -1]]))
            keep = np.zeros(n2, bool); keep[np.unique(lab2[mw])] = True; keep[b2] = False; keep[0] = False
            keep &= st2[:, cv2.CC_STAT_AREA] <= 2 * self.hole_max
            mw = mw | keep[lab2]
            mw = cv2.dilate(mw.astype(np.uint8), ell(2)) > 0
        m = cv2.dilate((mw | (hole & (ai_np > self.Q["hole_ai"]))).astype(np.uint8), ell(2))
        if not m.any(): return a
        mt = torch.from_numpy(m).to(dev).float()[None]
        gate = (ai > 0.3) | (torch.from_numpy(cv2.dilate(mw.astype(np.uint8), ell(4))).to(dev) > 0)
        return torch.maximum(a, blur_sigma(mt, 1.5)[0] * gate.float())

    def interior_colour(self, F, a, thr=0.9):
        H, W = self.H, self.W
        wgt = (a > thr).float()[None]; fill = None; h2 = (H // 2, W // 2)
        for s in (32, 8, 2):
            sz = (H // s, W // s)
            ws = area(wgt, sz); fs = area(F * wgt, sz)
            k = max(3, int(64 / s) | 1)
            num = blur(fs, k); den = blur(ws, k)
            est = num / den.clamp(min=1e-4); ok = (den > 1e-3).float()
            if s != 2: est, ok = up(est, h2), up(ok, h2, mode="nearest")
            fill = est if fill is None else est * ok + fill * (1 - ok)
        return up(fill, (H, W)).clamp(0, 1)

    def process(self, I, ai, ai_np):
        """I: (3,H,W) float GPU, ai: (H,W) float GPU, ai_np: same alpha as float32 numpy. Returns F (3,H,W), a (H,W)."""
        P, Q = self.P, self.Q
        Y = luma(I)
        dark = Y < Q["dark_ratio"] * self.YSg
        S = self.local_plate(I, ai, dark)
        lb = 1.0 - Y / luma(S).clamp(min=0.05)
        a = torch.maximum(self.key_alpha(I, S, Y), ((lb - Q["lb_lo"]) / (Q["lb_hi"] - Q["lb_lo"])).clamp(0, 1))
        a = self.hybrid(a, ai, ai_np)
        a = self.fill_holes(a, ai, ai_np)
        a3 = a[None]
        F = torch.where(a3 > 0.03, (I - (1 - a3) * S) / a3.clamp(min=0.03), I).clamp(0, 1)
        # despill
        r, g, b = F[0], F[1], F[2]
        spill = (g - (P["despill_wr"] * r + (1 - P["despill_wr"]) * b)).clamp(min=0) * P["despill_amt"]
        F = torch.stack([r, g - spill, b]) + (0.7152 * P["luma_comp"] * spill)[None]
        F = F.clamp(0, 1)
        # decontaminate (+ bleed under transparent pixels)
        lo, hi = 0.1, 0.85
        t = ((a - lo) / (hi - lo)).clamp(0, 1); t = (t * t * (3 - 2 * t))[None]
        C = self.interior_colour(F, a)
        F = torch.where(a3 < hi, F * t + C * (1 - t), F)
        F = torch.where(a3 > 0.03, F, C)
        return F, a

# ---------------------------------------------------------------- I/O
def to_gpu_u16(buf, h, w, ch=3):
    """gbrp16le planar bytes -> (3,H,W) RGB float 0..1 on the GPU (int16 view: MPS has no uint16)."""
    t = torch.from_numpy(np.frombuffer(buf, np.int16).reshape(3, h, w).copy()).to(dev).to(torch.float32)
    t = torch.where(t < 0, t + 65536.0, t) / 65535.0
    return t[[2, 0, 1]]

def pack_rgba(F, a):
    """-> gbrap16le planar bytes (G, B, R, A)."""
    x = torch.stack([F[1], F[2], F[0], a]).clamp(0, 1)
    v = ((x * 65535.0 + 0.5).floor() - 32768.0).to(torch.int16).cpu().numpy().view(np.uint16)
    return (v ^ 0x8000).tobytes()

def reader_cmd(clip, first, n):
    vf = ("scale={w}:{h}:in_color_matrix=bt709:in_range=tv:out_range=pc:flags=spline+accurate_rnd+full_chroma_int,format=gbrp16le"
          .format(w=clip.w, h=clip.h))
    if first > 0: vf = f"trim=start_frame={first},setpts=PTS-STARTPTS," + vf
    return ["ffmpeg", "-v", "error", "-i", clip.path, "-frames:v", str(n), "-vf", vf, "-f", "rawvideo", "-"]

def render(clip, work, out, first, count, plate, load_alpha, audio=True, log=print):
    work = Path(work)
    P = json.loads((work / "params.json").read_text())
    gk = GKey(plate, P)
    H, W = clip.h, clip.w; fsize = H * W * 3 * 2
    q_in, q_out = queue.Queue(maxsize=6), queue.Queue(maxsize=6)

    def read_frames():
        p = subprocess.Popen(reader_cmd(clip, first, count), stdout=subprocess.PIPE, bufsize=10 ** 8)
        from concurrent.futures import ThreadPoolExecutor
        pool = ThreadPoolExecutor(3)
        for k in range(count):
            fut = pool.submit(load_alpha, work, first + k)
            buf = p.stdout.read(fsize)
            if len(buf) < fsize: break
            q_in.put((k, buf, fut))
        q_in.put(None); p.stdout.close(); p.wait()

    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gbrap16le", "-s", f"{W}x{H}", "-r", clip.rate, "-i", "-"]
    if audio and clip.has_audio:
        cmd += ["-ss", f"{first / clip.fps:.6f}", "-i", clip.path, "-map", "0:v", "-map", "1:a"]
    cmd += ["-vf", TO709 + ",format=yuva444p12le", "-c:v", "prores_ks", "-profile:v", "4444", "-alpha_bits", "16",
            "-vendor", "apl0", "-pix_fmt", "yuva444p12le"] + TAGS
    if audio and clip.has_audio: cmd += ["-c:a", "pcm_s24le"]
    cmd += ["-t", f"{count / clip.fps:.6f}", str(out)]
    wp = subprocess.Popen(cmd, stdin=subprocess.PIPE, bufsize=10 ** 8)

    def write_frames():
        while True:
            b = q_out.get()
            if b is None: break
            wp.stdin.write(b)
        wp.stdin.close(); wp.wait()

    tr = threading.Thread(target=read_frames, daemon=True); tw = threading.Thread(target=write_frames, daemon=True)
    tr.start(); tw.start()
    t0 = time.time(); done = 0
    while True:
        item = q_in.get()
        if item is None: break
        k, buf, fut = item
        ai_np = fut.result()
        I = to_gpu_u16(buf, H, W, 3); ai = torch.from_numpy(ai_np).to(dev)
        F, a = gk.process(I, ai, ai_np)
        q_out.put(pack_rgba(F, a)); done += 1
        if done % 300 == 0:
            el = time.time() - t0
            log(f"{done}/{count} frames, {done / el:.2f} fps, eta {(count - done) / (done / el) / 60:.1f} min")
    q_out.put(None); tw.join()
    if wp.returncode: sys.exit(f"writer failed {wp.returncode}")
    if done != count: sys.exit(f"only {done}/{count} frames processed")
    log(f"GPU render done: {done} frames in {(time.time() - t0) / 60:.1f} min ({done / max(time.time() - t0, 1e-6):.2f} fps)")

"""greenscreen_fix: clean green-screen removal for talking-head footage (method proven 31 Oct 2026).

  preview  python gsfix.py preview <clip> [--out DIR] [--seconds 6] [--at SECONDS]
           Picks the hardest-motion stretch (or --at), keys it, writes three preview MP4s to approve.
  full     python gsfix.py full <clip> [--out DIR] [--frames A:B] [--cpu [--chunks 3]]
           The whole clip: <name>_transparent_ProRes4444.mov (alpha + original audio), <name>_fill.mp4 + <name>_matte.mp4
           (MP4 pair for Premiere's Track Matte Key), <name>_preview_on_grey_1080.mp4, READ_ME_for_editor.txt and qc.json,
           all verified.

  check    python gsfix.py check <clip> [--out DIR] [--at 5,20,41]
           Full-resolution head close-ups (source | on grey | matte) from the finished master, as PNGs: look at glasses,
           hair and hands before delivering.
  doctor   python gsfix.py doctor
           Checks Python, torch, the GPU, ffmpeg, the AI weights and free disk space, and runs a tiny test key.

Run with the tool's own Python (Mac: tools/matting-env/bin/python; Windows: env/Scripts/python.exe in the skill folder).
Everything runs locally; nothing is uploaded.
Method: clean plate of the empty screen -> colour-difference key against it -> AI person matte (Robust Video Matting,
GPL-3.0, local) only fills solid holes and removes specks -> screen unmixing at soft edges -> despill calibrated on the
person's own clean skin -> colour bleed under transparent pixels.
Since 10 Nov 2026 the key runs on the Apple GPU (gpukey.py) with the glasses fixes (local plate, luma floor, small-hole
and whole-hinge fill): about 3x faster, and dark glasses frames and glossy hinges stay solid. --cpu uses the original
keycore path in parallel chunks."""
import sys, os, json, time, argparse, subprocess, hashlib
from pathlib import Path
import numpy as np, cv2
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import keycore as K
from vio import Clip, read, read_rgba, Writer, TAGS

def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)

# cv2.imread/imwrite cannot open non-ASCII paths on Windows; these can.
def imwrite(path, img):
    ok, buf = cv2.imencode(Path(path).suffix or ".png", img)
    if not ok: raise RuntimeError(f"could not encode {path}")
    buf.tofile(str(path))

def imread(path, flags=cv2.IMREAD_UNCHANGED):
    return cv2.imdecode(np.fromfile(str(path), np.uint8), flags)

# ---------------------------------------------------------------- analysis: motion, cuts, clean plate
def analyze(clip, work):
    aj = work / "analysis.json"
    if aj.exists() and (work / "plate.npy").exists():
        return json.loads(aj.read_text())
    log("analysing motion and jump cuts")
    sw, sh = max(2, clip.w // 8 // 2 * 2), max(2, clip.h // 8 // 2 * 2)
    prev, e = None, []
    for f in read(clip, 0, None, scale=(sw, sh)):
        g = f.mean(-1); e.append(0.0 if prev is None else float(np.abs(g - prev).mean())); prev = g
    e = np.array(e); med = float(np.median(e))
    cuts = [i for i in range(1, len(e) - 1) if e[i] > max(3.5 * med, 0.02) and e[i] > 3 * np.median(e[max(0, i - 5):i + 6])]
    np.save(work / "motion.npy", e)

    log("building the clean plate (empty screen) from 48 frames")
    hw, hh = clip.w // 2 // 2 * 2, clip.h // 2 // 2 * 2
    acc = np.zeros((hh, hw, 3)); cnt = np.zeros((hh, hw)); thr = None
    ek = max(5, int(15 * hw / 1080)) | 1
    for t in np.linspace(0, clip.n - 1, 48).astype(int):
        f = next(read(clip, int(t), 1, scale=(hw, hh), exact=False))  # any frame will do here
        d = K.diff(f)
        if thr is None: thr = max(0.05, 0.35 * float(np.percentile(d, 90)))
        bg = cv2.erode((d > thr).astype(np.uint8), np.ones((ek, ek), np.uint8))
        acc += f * bg[..., None]; cnt += bg
    seen = cnt > 2
    if seen.mean() < 0.05: sys.exit("No green screen found in this clip (less than 5% of the frame is screen).")
    plate = acc / np.maximum(cnt, 1)[..., None]
    small = cv2.resize(plate.astype(np.float32), (hw // 8, hh // 8), interpolation=cv2.INTER_AREA)
    hole = (cv2.resize(seen.astype(np.uint8), (hw // 8, hh // 8), interpolation=cv2.INTER_AREA) == 0).astype(np.uint8)
    inp = cv2.inpaint((np.clip(small, 0, 1) * 255).astype(np.uint8), cv2.dilate(hole, np.ones((3, 3), np.uint8)), 25,
                      cv2.INPAINT_TELEA).astype(np.float32) / 255
    inp = cv2.GaussianBlur(cv2.resize(inp, (hw, hh), interpolation=cv2.INTER_CUBIC), (0, 0), 6)
    wgt = cv2.GaussianBlur(seen.astype(np.float32), (0, 0), 3)[..., None]
    plate = np.where(seen[..., None], plate, inp) * wgt + inp * (1 - wgt)
    np.save(work / "plate.npy", plate.astype(np.float32))
    imwrite(work / "clean_plate.png", (np.clip(plate, 0, 1)[..., ::-1] * 255).astype(np.uint8))
    a = {"cuts": cuts, "screen_threshold": thr, "screen_seen_pct": round(float(seen.mean() * 100), 1),
         "screen_rgb_median": np.median(plate[seen], 0).round(3).tolist()}
    aj.write_text(json.dumps(a, indent=1))
    log(f"screen RGB {a['screen_rgb_median']}, {len(cuts)} jump cuts")
    return a

def load_plate(clip, work):
    return cv2.resize(np.load(work / "plate.npy"), (clip.w, clip.h), interpolation=cv2.INTER_CUBIC).astype(np.float32)

# ---------------------------------------------------------------- AI person matte (RVM)
def ai_matte(clip, work, first, count, cuts, warmup=60):
    import torch
    sys.path.insert(0, str(HERE / "rvm"))
    from model import MattingNetwork
    from gpukey import pick_device
    dev = pick_device()
    net = MattingNetwork("resnet50").eval().to(dev)
    net.load_state_dict(torch.load(HERE / "rvm/weights/rvm_resnet50.pth", map_location=dev, weights_only=True))
    ratio = min(1.0, 480 / max(clip.w, clip.h))  # RVM works best with the long side at 256-512 px
    (work / "alpha").mkdir(exist_ok=True)
    f0 = max(0, first - warmup); cuts = set(cuts); rec = [None] * 4
    log(f"AI matte, frames {first}-{first + count - 1} on {dev}")
    with torch.no_grad():
        for i, f in enumerate(read(clip, f0, first + count - f0)):
            n = f0 + i
            if n in cuts: rec = [None] * 4  # jump cut: fresh memory
            fgr, pha, *rec = net(torch.from_numpy(f).permute(2, 0, 1)[None].to(dev), *rec, downsample_ratio=ratio)
            if n >= first:
                imwrite(work / f"alpha/{n:05d}.png", (np.clip(pha[0, 0].float().cpu().numpy(), 0, 1) * 65535 + .5).astype(np.uint16))

def load_alpha(work, n):
    return imread(work / f"alpha/{n:05d}.png").astype(np.float32) / 65535

# ---------------------------------------------------------------- skin calibration
def calibrate(clip, work, first, count, force=None):
    pj = work / "params.json"
    P = K.scaled(K.DEFAULTS, clip.w)
    try:  # the GPU keyer's own settings, written out so they can be changed by hand
        from gpukey import PLUS
        P.update(PLUS)
    except Exception:
        pass
    old = json.loads(pj.read_text()) if pj.exists() else {}
    P.update(old)  # keep every setting already in params.json, including ones changed by hand (lb_hi, hole_mean_ai, ...)
    if force is not None:
        P["despill_wr"] = force
    elif "despill_wr" in old:
        pass
    else:
        vals = []
        for n in np.linspace(first, first + count - 1, 8).astype(int):
            v = K.skin_wr(next(read(clip, int(n), 1)), load_alpha(work, int(n)), clip.w)
            if v is not None: vals.append(v)
        wr = float(np.clip(np.median(vals), 0.25, 0.45)) if vals else 0.35
        P["despill_wr"] = round(wr, 3)
        log(f"skin calibration: despill balance {P['despill_wr']} (from {len(vals)} frames; 0.35 is typical)")
    pj.write_text(json.dumps(P, indent=1))
    return P

# ---------------------------------------------------------------- rendering in parallel chunks
def chunk_worker(src, work, first, count, out):
    clip = Clip(src); work = Path(work)
    P = json.loads((work / "params.json").read_text()); S = load_plate(clip, work)
    w = Writer(out, "prores4444", clip.w, clip.h, clip.rate)
    for k, I in enumerate(read(clip, first, count)):
        F, a = K.process(I, S, load_alpha(work, first + k), P)
        w.write(np.dstack([F, a]))
    w.close()

def gpu_ok():
    try:
        from gpukey import dev
        return dev.type in ("cuda", "mps")
    except Exception:
        return False

METHOD_GPU = "gpukey on the GPU: local plate + luma floor (solid dark glasses frames) + small-hole and whole-hinge fill (glossy temple arms)"
METHOD_CPU = "keycore on the CPU in parallel chunks (original method, 31 Oct 2026)"

def render(clip, work, first, count, out, chunks, audio=True, cpu=False):
    if not cpu and gpu_ok():
        import gpukey
        from gpukey import dev, device_name
        log(f"rendering {count} frames on {device_name(dev)}")
        gpukey.render(clip, work, out, first, count, load_plate(clip, work), load_alpha, audio=audio, log=log)
        return METHOD_GPU
    return render_cpu(clip, work, first, count, out, chunks, audio) or METHOD_CPU

def render_cpu(clip, work, first, count, out, chunks, audio=True):
    parts, bounds = [], np.linspace(first, first + count, chunks + 1).astype(int)
    procs = []
    for i in range(chunks):
        a, b = int(bounds[i]), int(bounds[i + 1])
        part = work / f"part{i}.mov"; parts.append(part)
        procs.append(subprocess.Popen([sys.executable, str(HERE / "gsfix.py"), "_chunk", clip.path, str(work), str(a), str(b - a), str(part)]))
    log(f"rendering {count} frames in {chunks} parallel chunks")
    if any(p.wait() for p in procs): sys.exit("a render chunk failed")
    lst = work / "concat.txt"
    lst.write_text("".join("file '" + str(p).replace("'", "'\\''") + "'\n" for p in parts))
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst)]
    if audio and clip.has_audio:
        cmd += ["-ss", f"{first / clip.fps:.6f}", "-i", clip.path, "-map", "0:v", "-map", "1:a", "-c:a", "pcm_s24le"]
    cmd += ["-c:v", "copy", "-t", f"{count / clip.fps:.6f}"] + TAGS + [str(out)]
    subprocess.run(cmd, check=True)
    for p in parts: p.unlink()

def grey_preview(clip, master, path):
    """1080-wide check copy on warm grey with the audio: quick to watch on a phone."""
    w = 1080 if clip.w <= clip.h else 1920; h = int(round(clip.h * w / clip.w / 2)) * 2
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c=0x6e6a66:s={w}x{h}:r={clip.rate}", "-i", str(master),
                    "-filter_complex", f"[1:v]scale={w}:{h}:flags=lanczos,format=yuva444p[p];[0:v][p]overlay=shortest=1,format=yuv420p",
                    "-map", "1:a?", "-c:v", "libx264", "-crf", "18", "-preset", "fast", "-c:a", "aac", "-b:a", "192k", "-ac", "2",
                    "-movflags", "+faststart"] + TAGS + [str(path)], check=True)

def mp4_pair(master, fill, matte):
    sc = "scale=in_color_matrix=bt709:out_color_matrix=bt709:in_range=tv:out_range=tv:flags=accurate_rnd+full_chroma_int"
    common = ["-c:v", "libx264", "-preset", "medium", "-profile:v", "high", "-pix_fmt", "yuv420p", "-color_range", "tv", "-movflags", "+faststart"] + TAGS
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(master), "-map", "0:v", "-map", "0:a?", "-vf", sc + ",format=yuv420p",
                    "-crf", "14", "-c:a", "aac", "-b:a", "320k", "-ar", "48000", "-ac", "2"] + common + [str(fill)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(master), "-map", "0:v", "-vf",
                    "alphaextract,scale=out_range=tv:flags=accurate_rnd,format=yuv420p", "-crf", "10"] + common + [str(matte)], check=True)

# ---------------------------------------------------------------- checks
def frames_in(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=nb_frames", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True).stdout.strip()
    return int(out) if out.isdigit() else -1

def one_rgba(path, k, clip):
    t = max(0.0, (k - 0.5) / clip.fps)
    vf = "scale=in_color_matrix=bt709:in_range=tv:out_range=pc:flags=accurate_rnd+full_chroma_int,format=rgba64le"
    b = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.5f}", "-i", str(path), "-frames:v", "1", "-vf", vf, "-f", "rawvideo", "-"], capture_output=True).stdout
    return np.frombuffer(b, np.uint16).reshape(clip.h, clip.w, 4).astype(np.float32) / 65535

def pcm_md5(path, start=None, dur=None):
    cmd = ["ffmpeg", "-v", "error"] + (["-ss", f"{start:.6f}"] if start else []) + ["-i", str(path)]
    cmd += (["-t", f"{dur:.6f}"] if dur else []) + ["-map", "0:a", "-f", "s24le", "-c:a", "pcm_s24le", "-"]
    return hashlib.md5(subprocess.run(cmd, capture_output=True).stdout).hexdigest()

def verify(clip, master, fill, matte, first, count, chunks):
    q = {"frames_expected": count, "frames": {p.name: frames_in(p) for p in (master, fill, matte)}}
    checks = sorted({0, count - 1} | {int(b) - first for b in np.linspace(first, first + count, chunks + 1)[1:-1]})
    align = {}
    for k in checks:
        A = one_rgba(master, k, clip); solid = A[..., 3] > 0.99
        errs = {o: float(np.abs(A[..., :3] - next(read(clip, first + k + o, 1)))[solid].mean())
                for o in (-1, 0, 1) if 0 <= first + k + o < clip.n}
        align[k] = {"best_offset": min(errs, key=errs.get), "diff_at_0": round(errs[0], 4),
                    "transparent_pct": round(float((A[..., 3] < 0.01).mean() * 100), 1), "solid_pct": round(float(solid.mean() * 100), 1)}
    q["alignment"] = align
    if clip.has_audio and first == 0:
        q["audio_identical_to_source"] = pcm_md5(clip.path, dur=count / clip.fps) == pcm_md5(master)
    q["pass"] = all(v == count for v in q["frames"].values()) and all(a["best_offset"] == 0 for a in align.values()) \
        and q.get("audio_identical_to_source", True)
    return q

# ---------------------------------------------------------------- previews
def studio_bg(w, h):
    rng = np.random.default_rng(7)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    pool = np.clip(1 - np.sqrt(((x - w * .52) / (w * .78)) ** 2 + ((y - h * .30) / (h * .55)) ** 2), 0, 1) ** 1.6
    lo, hi = np.array([.36, .345, .325], np.float32), np.array([.74, .715, .675], np.float32)
    return (lo + (hi - lo) * pool[..., None] + rng.normal(0, .006, (h, w, 1))).astype(np.float32)

def previews(clip, master, first, count, outdir, stem):
    w2, h2, w4, h4 = clip.w // 2 // 2 * 2, clip.h // 2 // 2 * 2, clip.w // 4 // 2 * 2, clip.h // 4 // 2 * 2
    bg = studio_bg(clip.w, clip.h); grey = np.float32(0.5); mag = np.array([1, 0, 1], np.float32)
    au = dict(audio=clip.path, audio_start=first / clip.fps, duration=count / clip.fps)
    files = {k: outdir / f"{stem}_preview_{k}.mp4" for k in ("studio", "check", "closeup")}
    crop = None; W = {}
    for k, (A, I) in enumerate(zip(read_rgba(str(master), clip.w, clip.h), read(clip, first, count))):
        a = A[..., 3:]; over = lambda b: A[..., :3] * a + b * (1 - a)
        if crop is None:
            ys, xs = np.nonzero(A[..., 3] > 0.5)
            cx = int(np.median(xs)) if len(xs) else clip.w // 2; top = int(ys.min()) if len(ys) else 0
            x0 = int(np.clip(cx - w2 // 2, 0, clip.w - w2)); y0 = int(np.clip(top - clip.h // 30, 0, clip.h - h2))
            crop = (x0, y0)
            W["studio"] = Writer(str(files["studio"]), "h264", w2, h2, clip.rate, **au)
            W["check"] = Writer(str(files["check"]), "h264", w4 * 2, h4 * 2, clip.rate, **au)
            W["closeup"] = Writer(str(files["closeup"]), "h264", w2 * 2, h2, clip.rate, **au)
        sm = lambda img, s: cv2.resize(img, s, interpolation=cv2.INTER_AREA)
        W["studio"].write(sm(over(bg), (w2, h2)))
        W["check"].write(np.vstack([np.hstack([sm(over(grey), (w4, h4)), sm(over(mag), (w4, h4))]),
                                    np.hstack([sm(np.repeat(a, 3, -1), (w4, h4)), sm(I, (w4, h4))])]))
        x0, y0 = crop
        W["closeup"].write(np.hstack([over(bg)[y0:y0 + h2, x0:x0 + w2], over(mag)[y0:y0 + h2, x0:x0 + w2]]))
    for v in W.values(): v.close()
    return files

HDR_FIX = ("  Mac:     avconvert -p Preset3840x2160 -s in.mov -o out_sdr.mov\n"
           "  Windows: ffmpeg -i in.mov -vf \"zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=hable:desat=0,"
           "zscale=t=bt709:m=bt709:r=tv,format=yuv420p\" -c:v libx264 -crf 12 -preset slow -c:a copy out_sdr.mp4")

# ---------------------------------------------------------------- check: head close-ups from the finished master
def check(clip, master, out, times=None):
    """PNG per moment: source | on grey | matte, full resolution around the head (glasses, hair). Returns the paths."""
    n_list = [int(round(t * clip.fps)) for t in times] if times else list(np.linspace(clip.n * .08, clip.n * .92, 6).astype(int))
    d = out / "_check"; d.mkdir(exist_ok=True); files = []
    grey = np.array([0x6e, 0x6a, 0x66], np.float32) / 255
    for n in n_list:
        n = int(np.clip(n, 0, clip.n - 1))
        A = one_rgba(master, n, clip); I = next(read(clip, n, 1)); a = A[..., 3:]
        ys, xs = np.nonzero(A[..., 3] > 0.5)
        if not len(ys): continue
        top = int(ys.min()); side = int(min(clip.w, clip.h) * 0.42)
        row = xs[ys < top + side // 3]; cx = int(np.median(row)) if len(row) else clip.w // 2
        x0 = int(np.clip(cx - side // 2, 0, clip.w - side)); y0 = int(np.clip(top - side // 12, 0, clip.h - side))
        sl = (slice(y0, y0 + side), slice(x0, x0 + side))
        comp = A[..., :3] * a + grey * (1 - a)
        img = np.hstack([I[sl], comp[sl], np.repeat(a, 3, -1)[sl]])
        scale = min(1.0, 1800 / img.shape[1])
        img = cv2.resize((np.clip(img, 0, 1) * 255).astype(np.uint8)[..., ::-1], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        f = d / f"check_{n / clip.fps:06.2f}s_frame{n:05d}.png"; imwrite(f, img); files.append(f)
    return files

# ---------------------------------------------------------------- doctor: is this machine ready?
def doctor():
    import shutil, platform
    ok = True
    def line(good, what, detail=""):
        nonlocal ok
        ok &= bool(good); print(("  OK    " if good else "  FIX   ") + what + (f": {detail}" if detail else ""), flush=True)
    print(f"greenscreen_fix doctor ({platform.system()} {platform.release()}, Python {platform.python_version()})")
    line(sys.version_info >= (3, 10), "Python 3.10 or newer", sys.version.split()[0])
    for exe in ("ffmpeg", "ffprobe"):
        path = shutil.which(exe)
        ver = subprocess.run([exe, "-version"], capture_output=True, text=True).stdout.split("\n")[0] if path else "not found on PATH"
        line(path, exe, ver)
    if shutil.which("ffmpeg"):
        enc = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
        line("prores_ks" in enc and "libx264" in enc, "ffmpeg has the ProRes 4444 and H.264 encoders")
    try:
        import torch, gpukey
        line(True, "torch", torch.__version__ + (f", CUDA {torch.version.cuda}" if torch.version.cuda else ""))
        line(gpukey.dev.type != "cpu", "GPU", gpukey.device_name(gpukey.dev))
        if gpukey.dev.type == "cuda":
            free, total = torch.cuda.mem_get_info(); line(total > 6e9, "GPU memory", f"{total / 1e9:.1f} GB")
    except Exception as e:
        line(False, "torch", repr(e))
    w = HERE / "rvm/weights/rvm_resnet50.pth"
    line((HERE / "rvm/model").is_dir(), "Robust Video Matting code", str(HERE / "rvm"))
    line(w.exists() and w.stat().st_size > 50e6, "AI matte weights", str(w))
    free = shutil.disk_usage(Path.home()).free / 1e9
    line(free > 40, "free disk space", f"{free:.0f} GB (a 90 s vertical 4K job needs about 35 GB)")
    try:  # tiny synthetic key through the real GPU code: green screen, a person-shaped blob, dark glasses frame
        import torch, gpukey
        H, W = 384, 216; Sg = np.zeros((H, W, 3), np.float32); Sg[..., 1] = .55; Sg[..., 0] = Sg[..., 2] = .12
        I = Sg.copy(); yy, xx = np.mgrid[0:H, 0:W]
        body = ((xx - 108) / 60) ** 2 + ((yy - 170) / 120) ** 2 < 1; I[body] = (.62, .45, .38)
        I[(abs(yy - 120) < 3) & (abs(xx - 108) < 75)] = (.03, .05, .03)  # a thin dark frame reaching past the face
        ai = cv2.GaussianBlur(body.astype(np.float32), (0, 0), 2)
        P = K.scaled(K.DEFAULTS, W)
        gk = gpukey.GKey(Sg, P)
        F, a = gk.process(torch.from_numpy(I.transpose(2, 0, 1).copy()).to(gpukey.dev), torch.from_numpy(ai).to(gpukey.dev), ai)
        a = a.cpu().numpy()
        line(a[170, 108] > .98 and a[20, 20] < .02 and a[120, 180] > .9, "test key (person solid, screen clear, dark frame solid)",
             f"person {a[170, 108]:.2f}, screen {a[20, 20]:.2f}, frame past the face {a[120, 180]:.2f}")
    except Exception as e:
        line(False, "test key", repr(e))
    print("READY" if ok else "NOT READY: fix the lines marked FIX, then run doctor again")
    return 0 if ok else 1


EDITOR_NOTE = """{stem}: CLEAN GREEN-SCREEN REMOVAL

Made from "{src}". Same length, same {n} frames, same timing, {w} x {h}, {fps} fps.
Green spill is already corrected. Do NOT add Ultra Key or any despill on top.

OPTION 1 (easiest): {stem}_transparent_ProRes4444.mov
Real transparency. Premiere reads it directly. Put it where the green-screen clip was (same start point),
turn off the old clip and its Ultra Key. If you scaled or moved the person, copy the old clip's Motion
(right-click old clip > Copy, right-click new clip > Paste Attributes > Motion). Original audio inside (24-bit).

OPTION 2 (smaller): {stem}_fill.mp4 + {stem}_matte.mp4
MP4 cannot hold transparency, so it comes as picture (fill) + cut-out (matte, white = person).
1. Fill on the person's track at the same start point. 2. Matte on the track directly above, same start, eye icon OFF.
3. On the fill: Effects > Keying > Track Matte Key, Matte = the matte's track, Composite using = Matte Luma.
4. Turn off the old green-screen clip and its Ultra Key. Apply any Motion to both clips (or nest them).
The fill carries the original audio; the matte has none.
"""

# ---------------------------------------------------------------- main
def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_chunk":
        _, _, src, work, a, n, out = sys.argv
        return chunk_worker(src, work, int(a), int(n), out)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    if len(sys.argv) > 1 and sys.argv[1] == "doctor":
        sys.exit(doctor())
    ap.add_argument("mode", choices=["preview", "full", "check", "doctor"]); ap.add_argument("clip")
    ap.add_argument("--out", help="output folder (default: <clip name>_gsfix next to the clip)")
    ap.add_argument("--seconds", type=float, default=6.0, help="preview length")
    ap.add_argument("--at", type=float, help="preview start in seconds (default: the hardest-motion stretch)")
    ap.add_argument("--cpu", action="store_true", help="use the original CPU keyer (no glasses fixes) instead of the GPU keyer")
    ap.add_argument("--chunks", type=int, default=3, help="--cpu only: parallel render processes (3 suits a 16 GB M4)")
    ap.add_argument("--frames", help="full mode on a frame range A:B only (testing)")
    ap.add_argument("--despill-wr", type=float, help="override the automatic skin calibration (0.25-0.45)")
    ap.add_argument("--times", help="check mode: seconds to inspect, e.g. 5,20.5,41 (default: 6 spread over the clip)")
    a = ap.parse_args()
    t0 = time.time()
    clip = Clip(str(Path(a.clip).resolve()))
    if a.mode == "check":
        stem = Path(a.clip).stem.replace(" ", "_")
        out = Path(a.out).resolve() if a.out else Path(a.clip).resolve().parent / f"{stem}_gsfix"
        master = out / f"{stem}_transparent_ProRes4444.mov"
        if not master.exists(): sys.exit(f"no finished master at {master}: run full first")
        times = [float(t) for t in a.times.split(",")] if a.times else None
        for f in check(clip, master, out, times): print("  ", f)
        return
    if clip.hdr: sys.exit(f"HDR source ({clip.transfer}). Convert it to SDR first, then run on the SDR copy:\n" + HDR_FIX)
    stem = Path(a.clip).stem.replace(" ", "_")
    out = Path(a.out).resolve() if a.out else Path(a.clip).resolve().parent / f"{stem}_gsfix"
    work = out / "_work"; work.mkdir(parents=True, exist_ok=True)
    log("source:", clip.desc)
    an = analyze(clip, work)

    if a.mode == "preview":
        n = int(round(a.seconds * clip.fps))
        if a.at is not None: first = int(round(a.at * clip.fps))
        else:
            e = np.load(work / "motion.npy"); roll = np.convolve(e, np.ones(n) / n, mode="valid")
            first = int(np.argmax(roll))
        first = int(np.clip(first, 0, clip.n - n)); n = min(n, clip.n - first)
        log(f"preview: frames {first}-{first + n - 1} ({first / clip.fps:.1f} s to {(first + n) / clip.fps:.1f} s)")
        ai_matte(clip, work, first, n, an["cuts"])
        calibrate(clip, work, first, n, a.despill_wr)
        master = work / "preview_rgba.mov"
        render(clip, work, first, n, master, a.chunks, cpu=a.cpu)
        files = previews(clip, master, first, n, out, stem)
        log(f"done in {(time.time() - t0) / 60:.1f} min:"); [print("  ", f) for f in files.values()]
        print("   transparent test:", master)
        return

    first, count = 0, clip.n
    if a.frames:
        s, e_ = a.frames.split(":"); first, count = int(s), int(e_) - int(s)
    ai_matte(clip, work, first, count, an["cuts"], warmup=0 if first == 0 else 60)
    P = calibrate(clip, work, first, count, a.despill_wr)
    master, fill, matte = out / f"{stem}_transparent_ProRes4444.mov", out / f"{stem}_fill.mp4", out / f"{stem}_matte.mp4"
    method = render(clip, work, first, count, master, a.chunks, cpu=a.cpu)
    log("making the MP4 fill + matte pair"); mp4_pair(master, fill, matte)
    log("verifying"); q = verify(clip, master, fill, matte, first, count, a.chunks)
    preview = out / f"{stem}_preview_on_grey_1080.mp4"
    log("making the grey check preview"); grey_preview(clip, master, preview)
    q.update({"method": method, "source": clip.path, "source_desc": clip.desc, "params": P, "analysis": an, "minutes": round((time.time() - t0) / 60, 1)})
    (out / "qc.json").write_text(json.dumps(q, indent=1, default=str))
    (out / "READ_ME_for_editor.txt").write_text(EDITOR_NOTE.format(stem=stem, src=Path(a.clip).name, n=count, w=clip.w, h=clip.h, fps=f"{clip.fps:.3f}"), encoding="utf-8")
    log(f"{'PASS' if q['pass'] else 'CHECK FAILED, see qc.json'} in {q['minutes']} min")
    for f in (master, fill, matte, preview, out / "READ_ME_for_editor.txt", out / "qc.json"): print("  ", f)

if __name__ == "__main__":
    main()

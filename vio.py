"""Frame-exact ffmpeg I/O for greenscreen_fix. Frames are float32 RGB(A) 0..1. Every frame is addressed by number."""
import json, subprocess, numpy as np
from fractions import Fraction

class Clip:
    """Probe a source clip once: size (after rotation), frame rate, frame count, audio, transfer."""
    def __init__(self, path):
        info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path],
                                         capture_output=True, text=True, check=True).stdout)
        v = next(s for s in info["streams"] if s["codec_type"] == "video")
        self.path = path
        self.w, self.h = int(v["width"]), int(v["height"])
        rot = 0
        for sd in v.get("side_data_list", []):
            rot = int(sd.get("rotation", rot))
        rot = int(v.get("tags", {}).get("rotate", rot))
        if abs(rot) % 180 == 90:  # ffmpeg auto-rotates on decode, so the decoded frame is turned
            self.w, self.h = self.h, self.w
        self.rate = v["r_frame_rate"]
        self.fps = float(Fraction(self.rate))
        dur = float(v.get("duration") or info["format"]["duration"])
        self.n = int(v["nb_frames"]) if v.get("nb_frames") else int(round(dur * self.fps))
        self.has_audio = any(s["codec_type"] == "audio" for s in info["streams"])
        self.transfer = v.get("color_transfer", "unknown")
        self.hdr = self.transfer in ("arib-std-b67", "smpte2084")
        self.desc = f"{self.w}x{self.h} {self.fps:.3f} fps, {self.n} frames, {dur:.2f} s, {v.get('pix_fmt')}, {v.get('codec_name')}"

    def seek(self, n):
        """Half a frame early: ffmpeg returns the first frame with pts >= t, so this lands exactly on frame n."""
        return max(0.0, (n - 0.5) / self.fps)

def read(clip, first=0, n=None, scale=None, exact=True):
    """Yield frames first..first+n-1 as float32 RGB (Rec.709 limited range in, full range out).
    exact=True counts frames from the start of the file (trim filter): time seeks into H.264 exports can land one
    frame off (seen on a real job), which would put the AI matte on the wrong frame. A 1-minute 4K decode costs ~5 s.
    exact=False seeks by time: only for sampling where the exact frame does not matter (the clean plate)."""
    w, h = scale or (clip.w, clip.h)
    flt = "area" if scale else "spline"
    vf = (f"scale={w}:{h}:in_color_matrix=bt709:in_range=tv:out_range=pc:flags={flt}+accurate_rnd+full_chroma_int,format=rgb48le")
    if exact and first > 0:
        vf = f"trim=start_frame={first},setpts=PTS-STARTPTS," + vf
        cmd = ["ffmpeg", "-v", "error", "-i", clip.path]
    else:
        cmd = ["ffmpeg", "-v", "error", "-ss", f"{clip.seek(first):.5f}", "-i", clip.path]
    if n is not None: cmd += ["-frames:v", str(n)]
    cmd += ["-vf", vf, "-f", "rawvideo", "-"]
    yield from _pipe(cmd, w, h, 3)

def read_rgba(path, w, h):
    vf = "scale=in_color_matrix=bt709:in_range=tv:out_range=pc:flags=accurate_rnd+full_chroma_int,format=rgba64le"
    yield from _pipe(["ffmpeg", "-v", "error", "-i", path, "-vf", vf, "-f", "rawvideo", "-"], w, h, 4)

def _pipe(cmd, w, h, ch):
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=10**8)
    size = w * h * ch * 2
    try:
        while True:
            buf = p.stdout.read(size)
            if len(buf) < size: break
            yield np.frombuffer(buf, np.uint16).reshape(h, w, ch).astype(np.float32) / 65535.0
    finally:
        p.stdout.close(); p.kill(); p.wait()

TAGS = ["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709"]
TO709 = "scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int"

class Writer:
    """kind: 'prores4444' (RGBA, alpha master) or 'h264' (RGB preview). Optional audio from a source at a start time."""
    def __init__(self, out, kind, w, h, rate, audio=None, audio_start=0.0, duration=None):
        self.ch = 4 if kind == "prores4444" else 3
        pix = "rgba64le" if self.ch == 4 else "rgb48le"
        cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", pix, "-s", f"{w}x{h}", "-r", rate, "-i", "-"]
        if audio:
            cmd += ["-ss", f"{audio_start:.6f}", "-i", audio, "-map", "0:v", "-map", "1:a?"]
        if kind == "prores4444":
            cmd += ["-vf", TO709 + ",format=yuva444p12le", "-c:v", "prores_ks", "-profile:v", "4444", "-alpha_bits", "16",
                    "-vendor", "apl0", "-pix_fmt", "yuva444p12le"] + TAGS
            if audio: cmd += ["-c:a", "pcm_s24le"]
        else:
            cmd += ["-vf", TO709 + ",format=yuv420p", "-c:v", "libx264", "-crf", "16", "-preset", "medium",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart"] + TAGS
            if audio: cmd += ["-c:a", "aac", "-b:a", "256k", "-ac", "2", "-ar", "48000"]
        if duration: cmd += ["-t", f"{duration:.6f}"]
        self.p = subprocess.Popen(cmd + [out], stdin=subprocess.PIPE, bufsize=10**8)

    def write(self, img):
        self.p.stdin.write((np.clip(img, 0, 1) * 65535 + 0.5).astype(np.uint16).tobytes())

    def close(self):
        self.p.stdin.close(); self.p.wait()
        if self.p.returncode: raise RuntimeError(f"ffmpeg writer failed ({self.p.returncode})")

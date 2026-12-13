"""Keying core (proven Oct 2026): clean-plate colour-difference key, hybrid with an AI person matte,
screen unmixing, skin-calibrated despill, and colour bleed under transparent pixels. Float32 RGB 0..1."""
import numpy as np, cv2

DEFAULTS = dict(
    clip_black=0.06,     # key: raw alpha below this is screen (compression noise)
    clip_white=0.90,     # key: raw alpha above this is solid subject
    guide_r=4, guide_eps=1e-4,   # luma-guided refinement (undoes 4:2:0 chroma blockiness); scaled with resolution
    despill_wr=0.35,     # despill limit = wr*R + (1-wr)*B; auto-calibrated per person from their clean skin
    despill_amt=1.0,     # 1 = remove all measured spill
    luma_comp=0.6,       # share of the brightness the despill removes that is put back as neutral
    core_erode=9,        # hybrid: AI matte > 0.98, shrunk by this many px, is forced solid (fills LED/spill holes)
    band_px=48,          # hybrid: key islands touching the AI subject grown by this many px are always kept (chair etc.)
    speck_px=4000,       # hybrid: smaller key islands away from the subject are removed
)

def scaled(P, w):
    """Pixel-sized settings were tuned on 2160-wide frames; scale them to this clip's width."""
    s = w / 2160.0
    Q = dict(P)
    for k in ("guide_r", "core_erode", "band_px"):
        Q[k] = max(1, int(round(P[k] * s)))
    Q["speck_px"] = max(50, int(P["speck_px"] * s * s))
    return Q

def diff(x):
    return x[..., 1] - np.maximum(x[..., 0], x[..., 2])

def guided(I, p, r, eps):
    k = (2 * r + 1, 2 * r + 1)
    mI = cv2.boxFilter(I, -1, k); mp = cv2.boxFilter(p, -1, k)
    cIp = cv2.boxFilter(I * p, -1, k) - mI * mp
    vI = cv2.boxFilter(I * I, -1, k) - mI * mI
    a = cIp / (vI + eps); b = mp - a * mI
    return cv2.boxFilter(a, -1, k) * I + cv2.boxFilter(b, -1, k)

def key_alpha(I, S, P):
    raw = 1.0 - diff(I) / np.maximum(diff(S), 0.08)
    a = np.clip((raw - P["clip_black"]) / (P["clip_white"] - P["clip_black"]), 0, 1).astype(np.float32)
    luma = (I @ np.array([0.2126, 0.7152, 0.0722], np.float32)).astype(np.float32)
    return np.clip(guided(luma, a, P["guide_r"], P["guide_eps"]), 0, 1)

def unmix(I, S, a):
    a3 = a[..., None]
    F = (I - (1 - a3) * S) / np.maximum(a3, 0.03)
    return np.clip(np.where(a3 > 0.03, F, I), 0, 1).astype(np.float32)

def despill(F, P):
    r, g, b = F[..., 0], F[..., 1], F[..., 2]
    spill = np.maximum(g - (P["despill_wr"] * r + (1 - P["despill_wr"]) * b), 0) * P["despill_amt"]
    out = F.copy(); out[..., 1] = g - spill
    out += (0.7152 * P["luma_comp"] * spill)[..., None]
    return np.clip(out, 0, 1).astype(np.float32)

def hybrid_alpha(a_key, a_ai, P):
    ell = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
    core = cv2.erode((a_ai > 0.98).astype(np.uint8), ell(P["core_erode"]))
    a = np.maximum(a_key, cv2.GaussianBlur(core.astype(np.float32), (0, 0), 2) * (a_ai > 0.5))
    near = cv2.dilate((a_ai > 0.02).astype(np.uint8), ell(P["band_px"]))
    n, lab, st, _ = cv2.connectedComponentsWithStats((a > 0.02).astype(np.uint8), connectivity=8)
    if n > 1:
        touch = np.zeros(n, bool); touch[np.unique(lab[near > 0])] = True
        kill = (st[:, cv2.CC_STAT_AREA] < P["speck_px"]) & ~touch; kill[0] = False
        if kill.any(): a = np.where(kill[lab], 0, a)
    return np.clip(a, 0, 1).astype(np.float32)

def bleed(F, a, thr=0.03):
    """The person's own colour fill under fully transparent pixels (no green under the alpha)."""
    h, w = a.shape
    wgt = (a > 0.5).astype(np.float32)
    fill = None
    for s in (32, 8, 2):
        ws = cv2.resize(wgt, (w // s, h // s), interpolation=cv2.INTER_AREA)
        fs = cv2.resize(F * wgt[..., None], (w // s, h // s), interpolation=cv2.INTER_AREA)
        k = max(3, int(64 / s) | 1)
        num = cv2.GaussianBlur(fs, (k, k), 0); den = cv2.GaussianBlur(ws, (k, k), 0)
        est = cv2.resize(num / np.maximum(den, 1e-4)[..., None], (w, h), interpolation=cv2.INTER_LINEAR)
        ok = cv2.resize((den > 1e-3).astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)[..., None]
        fill = est if fill is None else est * ok + fill * (1 - ok)
    return np.where((a > thr)[..., None], F, np.clip(fill, 0, 1)).astype(np.float32)

def process(I, S, a_ai, P):
    """The approved method (Version C). Returns straight RGB and alpha."""
    a = hybrid_alpha(key_alpha(I, S, P), a_ai, P)
    return bleed(despill(unmix(I, S, a), P), a), a

def skin_wr(I, a_ai, w):
    """Despill balance from the person's own clean skin: for skin, G sits at wr between B and R.
    Uses skin-coloured pixels deep inside the AI matte, where green spill is weakest."""
    inner = cv2.erode((a_ai > 0.99).astype(np.uint8), np.ones((max(3, w // 54),) * 2, np.uint8)) > 0
    r, g, b = I[..., 0], I[..., 1], I[..., 2]
    skin = inner & (r > 0.25) & (r > g) & (g > b) & (r - b > 0.12)  # warm, saturated enough: skin, not shirt/chair
    if skin.sum() < 500: return None
    return float(np.median(((g - b) / np.maximum(r - b, 1e-3))[skin]))

import os, math, json, cv2, numpy as np
import meter_read3 as M

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEP = 0.5; N = int(360 / STEP)
KN = np.arange(0, 101, 10.0)
_ref = {}


def _rectify(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    d = M.find_dial(img, gray)
    if d is None: return None
    x, y, r = d
    pts = M.rim_points(gray, x, y, r)
    if len(pts) < 60: return None
    center, axes, t = M.fit_ellipse(pts)
    out_r = float(max(axes)); M1, size = M.rectify_matrix(center, axes, t, out_r)
    flat = cv2.warpAffine(img, M1, (size, size), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    return flat, 1.3 * out_r, out_r, M1, center


def _profile(flat, C, r):
    pol = cv2.warpPolar(flat, (int(r), N), (C, C), r, cv2.WARP_POLAR_LINEAR).astype(np.float32)
    band = pol[:, int(0.66 * r):int(0.76 * r)]
    b, g, rr = band[..., 0], band[..., 1], band[..., 2]
    P = np.stack([np.median(b - rr, axis=1), np.median(g - (rr + b) / 2, axis=1)], 1)
    return (P - P.mean(0)) / (P.std(0) + 1e-6)


def _shift(P, ref, lim=30):
    f = lambda k: float((np.roll(ref, k, axis=0) * P).sum())
    ks = range(-int(lim / STEP), int(lim / STEP) + 1)
    k = max(ks, key=f)
    a, b, c = f(k - 1), f(k), f(k + 1)
    off = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0
    return (k + off) * STEP, b / (N * 2)


def pivot(gray, ex, ey, r, win):
    w = int(win * r)
    x0, y0 = max(0, int(ex - w)), max(0, int(ey - w))
    sub = gray[y0:int(ey + w), x0:int(ex + w)]
    if sub.size == 0: return None
    bg = np.percentile(sub, 70)
    dark = (sub < bg - 0.45 * (bg - np.percentile(sub, 1))).astype(np.uint8) * 255
    k = max(3, int(round(0.045 * r)) | 1)
    op = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    cs, _ = cv2.findContours(op, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    best = None
    for c in cs:
        a = cv2.contourArea(c)
        if a < 0.3 * k * k: continue
        mm = cv2.moments(c)
        if mm['m00'] == 0: continue
        cx, cy = mm['m10'] / mm['m00'] + x0, mm['m01'] / mm['m00'] + y0
        s = a / (1 + (math.hypot(cx - ex, cy - ey) / (0.05 * r)) ** 2)
        if best is None or s > best[0]: best = (s, cx, cy)
    return None if best is None else (best[1], best[2])


def needle(gray, cx, cy, R, lo, hi, exclude=(), step=0.25):
    n = int(360 / step)
    pol = cv2.warpPolar(gray, (int(R * 2), n), (float(cx), float(cy)), float(R), cv2.WARP_POLAR_LINEAR).astype(np.float32)
    seg = 255 - pol[:, int(lo * R * 2):int(hi * R * 2)]
    seg = seg - cv2.blur(seg, (1, int(15 / step)))
    p = np.percentile(seg, 30, axis=1)
    p = np.convolve(np.r_[p[-3:], p, p[:3]], np.ones(5) / 5, 'same')[3:-3]
    ang = np.arange(n) * step
    for a0, a1 in exclude:
        p[((ang - a0) % 360) < ((a1 - a0) % 360)] = p.min()
    k = int(np.argmax(p)); base = np.median(p); top = p[k] - base
    cand = [k]
    for j in range(n):
        dj = abs(((j - k) * step + 180) % 360 - 180)
        if 4 < dj < 25 and p[j] >= p[j - 1] and p[j] >= p[(j + 1) % n] and p[j] - base > 0.45 * top:
            cand.append(j)
    k = min(cand, key=lambda j: math.sin(math.radians(j * step)))
    a, b, c = p[k - 1], p[k], p[(k + 1) % n]
    off = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0
    return ((k + off) * step) % 360, float((p[k] - base) / (np.std(p) + 1e-6))


def measure(img):
    if 'ref' not in _ref:
        _ref['ref'] = np.load(os.path.join(ROOT, 'config/meter_arc_ref.npy'))
    q = _rectify(img)
    if q is None: return None
    flat, C, r, M1, center = q
    s, cq = _shift(_profile(flat, C, r), _ref['ref'])
    M2 = cv2.getRotationMatrix2D((C, C), s, 1.0)
    up = cv2.warpAffine(cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY), M2, flat.shape[1::-1], flags=cv2.INTER_LINEAR)
    hp = pivot(up, C, C, r, 0.12) or M.hub(up, C, C, r, 0.07, -0.07, 0.07)
    sp = pivot(up, C, C + 0.45 * r, r, 0.20) or M.hub(up, C, C, r, 0.10, 0.30, 0.60)
    t_ang, tq = needle(up, hp[0], hp[1], r, 0.35, 0.80, exclude=[(50, 130)])
    h_ang, hq = needle(up, sp[0], sp[1], 0.30 * r, 0.30, 0.85)
    A = np.r_[M2, [[0, 0, 1]]] @ np.r_[M1, [[0, 0, 1]]]
    return {'dial': [round(center[0]), round(center[1]), round(r)], 'hub': [float(hp[0]), float(hp[1])],
            'small': [float(sp[0]), float(sp[1])], 't_ang': t_ang, 'h_ang': h_ang, 't_q': round(tq, 1),
            'h_q': round(hq, 1), 'rot': round(s, 2), 'cq': round(cq, 3), 'A': A[:2].tolist(), 'v': 4}


def apply(cal, m):
    t = float(np.polyval(cal['temp_lin'], M.t_lin(m['t_ang'])))
    h = float(np.interp(M.h_lin(m['h_ang']), cal['hum_knots_deg'], KN))
    return max(-30.0, min(50.0, t)), max(0.0, min(100.0, h))

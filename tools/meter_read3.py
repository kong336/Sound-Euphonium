#!/usr/bin/env python3
import json
import math
import os
import sys

import cv2
import numpy as np

AST = 0.5


def face_score(gray, c):
    x, y, r = c
    h, w = gray.shape
    if x - r < 0 or y - r < 0 or x + r > w or y + r > h:
        return -1
    yy, xx = np.ogrid[:h, :w]
    d = np.hypot(xx - x, yy - y)
    inner = gray[(d < 0.85 * r)]
    rim = gray[(d > 0.97 * r) & (d < 1.06 * r)]
    return float(np.median(inner) - np.median(rim))


def arc_score(hsv, c):
    x, y, r = c
    n = 360
    pol = cv2.warpPolar(hsv, (int(r), n), (float(x), float(y)), float(r), cv2.WARP_POLAR_LINEAR)
    s = pol[:, int(0.55 * r):int(0.80 * r)]
    H, S, V = s[..., 0].astype(int), s[..., 1].astype(int), s[..., 2].astype(int)
    col = (S > 80) & (V > 60)
    blue = (col & (H > 95) & (H < 130)).mean(1)
    red = (col & ((H < 10) | (H > 165))).mean(1)
    a = np.arange(n)
    left = (a > 160) & (a < 250)
    right = (a > 290) | (a < 20)
    return float(blue[left].mean() + red[right].mean() - blue[right].mean() - red[left].mean())


def find_dial(img, gray):
    S = 0.5
    sm = cv2.resize(img, None, fx=S, fy=S, interpolation=cv2.INTER_AREA)
    sg = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY)
    h = sg.shape[0]
    hsv = cv2.cvtColor(sm, cv2.COLOR_BGR2HSV)
    g = cv2.medianBlur(sg, 5)
    best = None
    for p2 in (40, 28, 20):
        cs = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, 1.2, 10, param1=110, param2=p2,
                              minRadius=int(0.08 * h), maxRadius=int(0.30 * h))
        if cs is None:
            continue
        for c in cs[0][:400]:
            s = arc_score(hsv, tuple(map(float, c)))
            if s > 0.15 and (best is None or s > best[0]):
                best = (s, tuple(map(float, c)))
        if best is not None:
            break
    if best is None:
        return None
    x, y, r = (v / S for v in best[1])
    pol = cv2.warpPolar(gray, (int(1.3 * r), 360), (x, y), 1.3 * r, cv2.WARP_POLAR_LINEAR)
    prof = np.median(pol.astype(np.float32), axis=0)
    rr = np.arange(len(prof))
    lo, hi = int(0.8 * r), min(len(prof) - 8, int(1.25 * r))
    if hi > lo + 2:
        v = [np.mean(prof[k - 12:k - 3]) - np.mean(prof[k:k + 6]) for k in range(lo, hi)]
        r = float(rr[lo + int(np.argmax(v))])
    return x, y, r


def hub(gray, x, y, r, fx, fy0, fy1):
    pad = int(0.1 * r)
    x0, x1 = int(max(0, x - fx * r)), int(x + fx * r)
    y0, y1 = int(max(0, y + fy0 * r)), int(y + fy1 * r)
    big = gray[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad].astype(np.float32)
    b = cv2.GaussianBlur(big, (0, 0), max(1.5, 0.03 * r))
    oy, ox = y0 - max(0, y0 - pad), x0 - max(0, x0 - pad)
    sub = b[oy:oy + (y1 - y0), ox:ox + (x1 - x0)]
    _, _, mn, _ = cv2.minMaxLoc(sub)
    return x0 + mn[0], y0 + mn[1]


def needle(gray, cx, cy, R, lo, hi, exclude=(), pct=35, deglare=False):
    n = int(360 / AST)
    pol = cv2.warpPolar(gray, (int(R), n), (float(cx), float(cy)), float(R), cv2.WARP_POLAR_LINEAR)
    seg = 255 - pol[:, int(lo * R):int(hi * R)].astype(np.float32)
    if deglare:
        seg = seg - cv2.blur(seg, (1, int(15 / AST)))
        seg = seg - np.median(seg, axis=0, keepdims=True)
    p = np.percentile(seg, pct, axis=1)
    p = np.convolve(np.r_[p[-4:], p, p[:4]], np.ones(5) / 5, 'same')[4:-4]
    ang = np.arange(n) * AST
    for a0, a1 in exclude:
        p[((ang - a0) % 360) < ((a1 - a0) % 360)] = p.min()
    k = int(np.argmax(p))
    return k * AST, float((p[k] - np.median(p)) / (np.std(p) + 1e-6))


def rim_points(gray, x, y, r):
    R = 1.35 * r
    pol = cv2.warpPolar(gray, (int(R), 360), (float(x), float(y)), R, cv2.WARP_POLAR_LINEAR).astype(np.float32)
    pol = cv2.GaussianBlur(pol, (0, 0), 1.5)
    k0, k1 = int(0.75 * r), min(pol.shape[1] - 8, int(1.3 * r))
    pts = []
    for a in range(360):
        if 55 < a < 125:
            continue
        prof = pol[a]
        best, kb = -1e9, None
        for k in range(k0, k1):
            v = prof[k - 8:k - 2].mean() - prof[k + 1:k + 7].mean()
            if v > best:
                best, kb = v, k
        if best > 25:
            t = math.radians(a)
            pts.append((x + kb * math.cos(t), y + kb * math.sin(t)))
    return np.array(pts, np.float32)


def fit_ellipse(pts):
    keep = np.ones(len(pts), bool)
    for _ in range(3):
        (cx, cy), (w, h), ang = cv2.fitEllipse(pts[keep])
        t = math.radians(ang)
        u = (pts[:, 0] - cx) * math.cos(t) + (pts[:, 1] - cy) * math.sin(t)
        v = -(pts[:, 0] - cx) * math.sin(t) + (pts[:, 1] - cy) * math.cos(t)
        res = np.abs(np.hypot(u / (w / 2), v / (h / 2)) - 1)
        keep = res < max(0.02, np.percentile(res, 80))
    return (cx, cy), (w / 2, h / 2), t


def rectify_matrix(center, axes, t, out_r):
    a, b = axes
    R = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    L = R @ np.diag([out_r / a, out_r / b]) @ R.T
    C = 1.3 * out_r
    off = np.array([C, C]) - L @ np.array(center)
    return np.c_[L, off], int(2 * C)


RING0, RING_SPAN = 150.0, 240.0


def ring_rotation(gray, C, r, avoid=None):
    STEP = 0.25
    n = int(360 / STEP)
    pol = cv2.warpPolar(gray, (int(r), n), (C, C), r, cv2.WARP_POLAR_LINEAR).astype(np.float32)
    ring = pol[:, int(0.79 * r):int(0.91 * r)]
    hp = ring - cv2.blur(ring, (1, int(2.5 / STEP)))
    e = np.abs(hp).mean(axis=1)
    e = np.convolve(np.r_[e[-12:], e, e[:12]], np.ones(25) / 25, 'same')[12:-12]
    ang = np.arange(n) * STEP
    if avoid is not None:
        e[np.abs((ang - avoid + 180) % 360 - 180) < 4] = np.median(e)
    z = (e - np.median(e)) / (np.std(e) + 1e-6)
    cs = np.r_[0, np.cumsum(np.r_[z, z])]
    w = int(RING_SPAN / STEP)
    best = (-1e9, 0.0)
    for d in np.arange(-25, 25.01, STEP):
        i0 = int(((RING0 + d) % 360) / STEP)
        s = (cs[i0 + w] - cs[i0]) - (cs[i0 + n] - cs[i0 + w])
        if s > best[0]:
            best = (s, d)
    return float(best[1]), float(best[0] / n)


def measure(img, correct=True):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    d = find_dial(img, gray)
    if d is None:
        return None
    if not correct:
        return measure_plain(gray, *d)
    x, y, r = d
    pts = rim_points(gray, x, y, r)
    if len(pts) < 60:
        return measure_plain(gray, *d)
    center, axes, t = fit_ellipse(pts)
    out_r = float(max(axes))
    M1, size = rectify_matrix(center, axes, t, out_r)
    C = 1.3 * out_r
    flat = cv2.warpAffine(gray, M1, (size, size), flags=cv2.INTER_LINEAR, borderValue=0)
    hx, hy = hub(flat, C, C, out_r, 0.07, -0.07, 0.07)
    a0, _ = needle(flat, hx, hy, out_r, 0.35, 0.80, pct=40, deglare=True)
    delta, tq = ring_rotation(flat, C, out_r, avoid=a0)
    M2 = cv2.getRotationMatrix2D((C, C), delta, 1.0)
    up = cv2.warpAffine(flat, M2, (size, size), flags=cv2.INTER_LINEAR, borderValue=0)
    m = measure_plain(up, C, C, out_r)
    A = np.r_[M2, [[0, 0, 1]]] @ np.r_[M1, [[0, 0, 1]]]
    Ai = np.linalg.inv(A)
    back = lambda p: [round(float(v)) for v in (Ai @ [p[0], p[1], 1])[:2]]
    m.update(hub_img=back(m['hub']), small_img=back(m['small']), rot=round(delta, 2), rot_q=round(tq, 1),
             squash=round(float(min(axes) / max(axes)), 3), A=A[:2].tolist())
    m['dial'] = [round(center[0]), round(center[1]), round(out_r)]
    return m


def measure_plain(gray, x, y, r):
    hx, hy = hub(gray, x, y, r, 0.07, -0.07, 0.07)
    t_ang, t_q = needle(gray, hx, hy, r, 0.35, 0.80, exclude=[(50, 130)], pct=40, deglare=True)
    sx, sy = hub(gray, x, y, r, 0.10, 0.30, 0.60)
    h_ang, h_q = needle(gray, sx, sy, 0.30 * r, 0.25, 0.85)
    return {'dial': [round(x), round(y), round(r)], 'hub': [round(hx), round(hy)], 'small': [round(sx), round(sy)],
            't_ang': t_ang, 't_q': round(t_q, 1), 'h_ang': h_ang, 'h_q': round(h_q, 1)}


def t_lin(a):
    return (a - 90) % 360


def h_lin(a):
    return (a - 270) % 360


def fit(rows):
    A = np.array([[t_lin(q['m']['t_ang']), 1] for q in rows]); b = np.array([q['temp'] for q in rows], float)
    keep = np.ones(len(b), bool)
    while True:
        tk = np.linalg.lstsq(A[keep], b[keep], rcond=None)[0]
        res = np.abs(A @ tk - b)
        res[~keep] = 0
        if res.max() < 4 or keep.sum() <= 4:
            break
        keep[int(np.argmax(res))] = False
    tk = tk.tolist()
    x = np.array([h_lin(q['m']['h_ang']) for q in rows]); y = np.array([q['humidity'] for q in rows], float)
    keep = np.ones(len(y), bool)
    while True:
        hk = np.polyfit(x[keep], y[keep], 2)
        res = np.abs(np.polyval(hk, x) - y)
        res[~keep] = 0
        if res.max() < 8 or keep.sum() <= 5:
            break
        keep[int(np.argmax(res))] = False
    return {'temp_lin': tk, 'hum_poly': hk.tolist()}


def apply(cal, m):
    t = cal['temp_lin'][0] * t_lin(m['t_ang']) + cal['temp_lin'][1]
    h = float(np.polyval(cal['hum_poly'], h_lin(m['h_ang'])))
    return max(-30.0, min(50.0, t)), max(0.0, min(100.0, h))


def draw(img, m, text, path):
    v = img.copy()
    x, y, r = m['dial']
    A = np.r_[np.array(m['A']), [[0, 0, 1]]] if 'A' in m else np.eye(3)
    Ai = np.linalg.inv(A)
    to_img = lambda p: tuple(int(round(float(c))) for c in (Ai @ [p[0], p[1], 1])[:2])
    cv2.circle(v, (x, y), r, (0, 255, 0), 2)
    for (cx, cy), a, L, col in ((m['hub'], m['t_ang'], 0.8 * r, (0, 0, 255)), (m['small'], m['h_ang'], 0.3 * r, (255, 0, 0))):
        tip = (cx + L * math.cos(math.radians(a)), cy + L * math.sin(math.radians(a)))
        cv2.line(v, to_img((cx, cy)), to_img(tip), col, 3)
        cv2.circle(v, to_img((cx, cy)), 5, col, -1)
    cv2.putText(v, text, (max(0, x - r), max(30, y - r - 15)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
    cv2.imwrite(path, v[max(0, y - r - 60):y + r + 20, max(0, x - r - 20):x + r + 20])


def main(a):
    dbg = a[a.index('--debug') + 1] if '--debug' in a else None
    if dbg:
        os.makedirs(dbg, exist_ok=True)
    if '--truth' in a:
        tf = a[a.index('--truth') + 1]
        base = os.path.dirname(tf)
        rows, imgs = [], {}
        for line in open(tf, encoding='utf-8'):
            t = json.loads(line)
            img = cv2.imread(os.path.join(base, t['file']))
            m = measure(img)
            if m is None:
                print('NO DIAL', t['file']); continue
            t['m'] = m; rows.append(t); imgs[t['file']] = img
        if '--save-calib' in a:
            cal = fit(rows)
            json.dump(cal, open(a[a.index('--save-calib') + 1], 'w'), indent=1)
            print('saved', cal)
            return
        te, he = [], []
        for i, r in enumerate(rows):
            cal = fit([q for j, q in enumerate(rows) if j != i])
            t, h = apply(cal, r['m'])
            te.append(t - r['temp']); he.append(h - r['humidity'])
            m = r['m']
            print('%s %-6s %-7s T true %5.1f read %5.1f err %+5.1f (ang %5.1f q %4.1f) | H true %3d read %5.1f err %+5.1f (ang %5.1f q %4.1f) rot %s q %s squash %s' % (
                os.path.basename(r['file'])[:6], r.get('set', ''), 'covered' if r.get('covered') else 'open',
                r['temp'], t, t - r['temp'], m['t_ang'], m['t_q'], r['humidity'], h, h - r['humidity'], m['h_ang'], m['h_q'],
                m.get('rot'), m.get('rot_q'), m.get('squash')))
            if dbg:
                draw(imgs[r['file']], m, 'T %.1f (%.1f)  H %.0f (%d)' % (t, r['temp'], h, r['humidity']),
                     os.path.join(dbg, os.path.basename(r['file'])[:9] + '.jpg'))
        te, he = np.abs(te), np.abs(he)
        print('TEMP  mean |err| %.1f  max %.1f  within 2C: %d/%d' % (te.mean(), te.max(), (te <= 2).sum(), len(te)))
        print('HUMID mean |err| %.1f  max %.1f  within 5%%: %d/%d' % (he.mean(), he.max(), (he <= 5).sum(), len(he)))
    else:
        img = cv2.imread(a[0])
        m = measure(img)
        if m is None:
            print(json.dumps({'error': 'no dial'})); return
        cf = a[a.index('--calib') + 1] if '--calib' in a else os.path.join(os.path.dirname(__file__), '..', 'config', 'meter_calib.json')
        t, h = apply(json.load(open(cf)), m)
        print(json.dumps(dict(m, temp=round(t, 1), humidity=round(h)), ensure_ascii=False))
        if dbg:
            draw(img, m, 'T %.1f  H %.0f' % (t, h), os.path.join(dbg, 'meter_' + os.path.basename(a[0])))


if __name__ == '__main__':
    main(sys.argv[1:])

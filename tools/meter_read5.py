import os, math, cv2, numpy as np
import meter_read3 as M
import meter_read4 as M4


def arc_center(upc, cx, cy, rlo, rhi, step=2.0):
    n = int(360 / step)
    R = float(rhi)
    pol = cv2.warpPolar(upc, (int(R) * 2, n), (float(cx), float(cy)), R, cv2.WARP_POLAR_LINEAR).astype(np.int16)
    sat = pol.max(axis=2) - pol.min(axis=2)
    i0 = int(rlo / R * pol.shape[1])
    pts = []
    for k in range(n):
        s = sat[k, i0:]
        idx = np.nonzero(s > 70)[0]
        if len(idx) < 3: continue
        j = i0 + idx[0]
        if not (sat[k, j:j + 3] > 70).all(): continue
        rad = j * R / pol.shape[1]; a = math.radians(k * step)
        pts.append((cx + rad * math.cos(a), cy + rad * math.sin(a)))
    if len(pts) < 0.4 * n: return None
    P = np.array(pts)
    for _ in range(2):
        A = np.c_[2 * P, np.ones(len(P))]; b = (P ** 2).sum(1)
        x, y, c = np.linalg.lstsq(A, b, rcond=None)[0]
        rr = math.sqrt(c + x * x + y * y)
        res = np.abs(np.hypot(P[:, 0] - x, P[:, 1] - y) - rr)
        keep = res < max(1.0, 2.5 * np.median(res))
        if keep.all(): break
        P = P[keep]
    return (float(x), float(y), float(rr), len(P))


def measure(img, mode='max'):
    if 'ref' not in M4._ref:
        M4._ref['ref'] = np.load(os.path.join(M4.ROOT, 'config/meter_arc_ref.npy'))
    q = M4._rectify(img)
    if q is None: return None
    flat, C, r, M1, center = q
    s, cq = M4._shift(M4._profile(flat, C, r), M4._ref['ref'])
    M2 = cv2.getRotationMatrix2D((C, C), s, 1.0)
    upc = cv2.warpAffine(flat, M2, flat.shape[1::-1], flags=cv2.INTER_LINEAR)
    gray = cv2.cvtColor(upc, cv2.COLOR_BGR2GRAY)
    ink = upc.max(axis=2) if mode in ('max', 'mix') else gray
    if mode == 'mix':
        ink = cv2.addWeighted(gray, 0.5, ink, 0.5, 0)
    hp = M4.pivot(gray, C, C, r, 0.12) or M.hub(gray, C, C, r, 0.07, -0.07, 0.07)
    sp = M4.pivot(gray, C, C + 0.45 * r, r, 0.20) or M.hub(gray, C, C, r, 0.10, 0.30, 0.60)
    if mode == 'arc':
        ink = upc.max(axis=2)
        hc = arc_center(upc, hp[0], hp[1], 0.50 * r, 0.80 * r)
        sc = arc_center(upc, sp[0], sp[1], 0.22 * r, 0.42 * r)
        if hc and math.hypot(hc[0] - hp[0], hc[1] - hp[1]) < 0.06 * r: hp = hc[:2]
        if sc and math.hypot(sc[0] - sp[0], sc[1] - sp[1]) < 0.06 * r: sp = sc[:2]
    t_ang, tq = M4.needle(ink, hp[0], hp[1], r, 0.35, 0.80, exclude=[(50, 130)])
    h_ang, hq = M4.needle(ink, sp[0], sp[1], 0.30 * r, 0.30, 0.85)
    A = np.r_[M2, [[0, 0, 1]]] @ np.r_[M1, [[0, 0, 1]]]
    return {'dial': [round(center[0]), round(center[1]), round(r)], 'hub': [float(hp[0]), float(hp[1])],
            'small': [float(sp[0]), float(sp[1])], 't_ang': t_ang, 'h_ang': h_ang, 't_q': round(tq, 1),
            'h_q': round(hq, 1), 'rot': round(s, 2), 'cq': round(cq, 3), 'A': A[:2].tolist(), 'v': 5, 'mode': mode}


apply = M4.apply

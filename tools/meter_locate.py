#!/usr/bin/env python3
import sys, json, math
import numpy as np, cv2

W0 = 960.0


def _blobs(mask, min_area):
    n, _, st, ce = cv2.connectedComponentsWithStats(mask, 8)
    return [(ce[i][0], ce[i][1], st[i][4], st[i][2], st[i][3]) for i in range(1, n) if st[i][4] >= min_area]


def locate(img):
    H, W = img.shape[:2]
    s = min(1.0, W0 / W)
    im = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
    h, w = im.shape[:2]
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    hh, sa, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    k = np.ones((3, 3), np.uint8)
    blue = cv2.morphologyEx(((hh >= 95) & (hh <= 130) & (sa >= 55) & (v >= 60)).astype(np.uint8), cv2.MORPH_CLOSE, k, iterations=2)
    red = cv2.morphologyEx((((hh <= 10) | (hh >= 168)) & (sa >= 55) & (v >= 70)).astype(np.uint8), cv2.MORPH_CLOSE, k, iterations=2)
    white = ((sa <= 60) & (v >= 140)).astype(np.uint8)
    gray = cv2.medianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), 5)
    best = None
    B = sorted(_blobs(blue, 25), key=lambda b: -b[2])[:10]; R = sorted(_blobs(red, 15), key=lambda b: -b[2])[:10]
    for bx, by, ba, bw_, bh_ in B:
        for rx, ry, ra, rw_, rh_ in R:
            d = math.hypot(rx - bx, ry - by)
            if not (0.05 * w <= d <= 0.30 * w): continue
            if rx <= bx: continue
            if abs(ry - by) > 0.8 * d: continue
            if not (0.08 <= ra / float(ba) <= 6.0): continue
            mx, my = (bx + rx) / 2.0, (by + ry) / 2.0
            r0 = d / 1.55
            x1, x2 = int(max(0, mx - 1.6 * r0)), int(min(w, mx + 1.6 * r0)); y1, y2 = int(max(0, my - 1.6 * r0)), int(min(h, my + 1.6 * r0))
            roi = gray[y1:y2, x1:x2]
            if roi.shape[0] < 20 or roi.shape[1] < 20: continue
            cs = cv2.HoughCircles(roi, cv2.HOUGH_GRADIENT, dp=1.2, minDist=8, param1=120, param2=18,
                                  minRadius=int(0.7 * r0), maxRadius=int(1.4 * r0))
            cands = [(mx, my, r0, False)]
            if cs is not None:
                cands += [(c[0] + x1, c[1] + y1, c[2], True) for c in cs[0][:12]]
            a1, a2 = int(max(0, mx - 2.4 * r0)), int(min(w, mx + 2.4 * r0)); b1, b2 = int(max(0, my - 2.4 * r0)), int(min(h, my + 2.4 * r0))
            cb, cr, cw = blue[b1:b2, a1:a2], red[b1:b2, a1:a2], white[b1:b2, a1:a2]
            yy, xx = np.ogrid[b1:b2, a1:a2]
            for cx, cy, r, hough in cands:
                if math.hypot(cx - mx, cy - my) > 0.6 * r: continue
                d2 = (xx - cx) ** 2 + (yy - cy) ** 2
                ring = (d2 <= (1.0 * r) ** 2) & (d2 >= (0.6 * r) ** 2); inner = d2 <= (0.9 * r) ** 2
                nr = max(1, int(ring.sum())); ni = max(1, int(inner.sum()))
                fb = float(cb[ring].sum()) / nr; fr = float(cr[ring].sum()) / nr; fw = float(cw[inner].sum()) / ni
                out_ring = (d2 <= (1.5 * r) ** 2) & (d2 > (1.1 * r) ** 2); no = max(1, int(out_ring.sum()))
                fo = float(cb[out_ring].sum() + cr[out_ring].sum()) / no
                if fb < 0.03 or fr < 0.02 or fr > 0.20 or fw < 0.64 or fo > 1.5 * (fb + fr): continue
                left = ring & (xx < cx); right = ring & (xx >= cx)
                bl, br_ = float(cb[left].sum()), float(cb[right].sum()); rl, rr = float(cr[left].sum()), float(cr[right].sum())
                if bl < 3 * br_ or rr < 3 * rl: continue
                if not hough: continue
                score = min(fb, 0.12) / 0.12 + min(fr, 0.10) / 0.10 + fw + (0.5 if hough else 0.0)
                if best is None or score > best['score']:
                    best = dict(cx=cx / s, cy=cy / s, r=r / s, score=round(score, 3), blue=round(fb, 3), red=round(fr, 3),
                                white=round(fw, 3), hough=hough)
                    if score >= 2.6: return best
    if best and best['score'] < 2.2:
        return None
    return best


if __name__ == '__main__':
    for f in sys.argv[1:]:
        img = cv2.imread(f)
        r = locate(img) if img is not None else None
        print(json.dumps(dict(file=f.split('/')[-1], W=None if img is None else img.shape[1], dial=r)))

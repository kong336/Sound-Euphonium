#!/usr/bin/env python3
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path('/home/mowen/rc')
EXT = json.loads((ROOT / 'config/camera_extrinsics.json').read_text())
K = np.array(EXT.get('intrinsics_color', {}).get('K') or [482.7, 0, 322.1, 0, 483.0, 237.6, 0, 0, 1], float).reshape(3, 3)
W0, H0 = 640, 480
H = EXT['camera_height_m']
PITCH = math.radians(EXT['pitch_down_deg'])
ROLL = math.radians(EXT['roll_deg'])

X_MIN, X_MAX, Y_MAX, RES = 0.30, 1.30, 0.70, 0.01
LANE_WIDTH = 0.60


def build_map():
    xs = np.arange(X_MAX, X_MIN, -RES)
    ys = np.arange(Y_MAX, -Y_MAX, -RES)
    Y, X = np.meshgrid(ys, xs)
    right, down, fwd = -Y, np.full_like(X, H), X
    cp, sp = math.cos(PITCH), math.sin(PITCH)
    xc, yc, zc = right, cp * down - sp * fwd, sp * down + cp * fwd
    cr, sr = math.cos(ROLL), math.sin(ROLL)
    xc, yc = cr * xc + sr * yc, -sr * xc + cr * yc
    u = K[0, 0] * xc / zc + K[0, 2]
    v = K[1, 1] * yc / zc + K[1, 2]
    return u.astype(np.float32), v.astype(np.float32), xs, ys


MAPU, MAPV, XS, YS = build_map()


def bev(img):
    if img.shape[1] != W0:
        img = cv2.resize(img, (W0, H0), interpolation=cv2.INTER_AREA)
    return cv2.remap(img, MAPU, MAPV, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def white_mask(b):
    hsv = cv2.cvtColor(b, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2].astype(np.int16)
    th = cv2.morphologyEx(hsv[:, :, 2], cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
    m = (th > 55) & (v > 150) & (hsv[:, :, 1] < 60)
    m = m.astype(np.uint8) * 255
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))


def detect(img):
    b = bev(img)
    m = white_mask(b)
    segs = cv2.HoughLinesP(m, 1, np.pi / 180, threshold=25, minLineLength=20, maxLineGap=8)
    cand = []
    if segs is not None:
        for c0, r0, c1, r1 in segs[:, 0]:
            x0, y0 = XS[r0], YS[c0]
            x1, y1 = XS[r1], YS[c1]
            if abs(x1 - x0) < 1e-6:
                continue
            ang = math.atan2(y1 - y0, x1 - x0)
            if ang > math.pi / 2:
                ang -= math.pi
            if ang < -math.pi / 2:
                ang += math.pi
            if abs(ang) > math.radians(25):
                continue
            yat0 = y0 - x0 * math.tan(ang)
            cand.append((yat0, ang, math.hypot(c1 - c0, r1 - r0)))
    lines = []
    for y, a, s in sorted(cand):
        if lines and abs(lines[-1]['y0'] - y) < 0.04 and abs(lines[-1]['angle'] - a) < 0.15:
            L = lines[-1]
            w = L['support'] + s
            L['y0'] = (L['y0'] * L['support'] + y * s) / w
            L['angle'] = (L['angle'] * L['support'] + a * s) / w
            L['support'] = w
        else:
            lines.append({'y0': y, 'angle': a, 'support': s})
    lines = [L for L in lines if L['support'] >= 40]
    best, left, right = None, None, None
    for l in lines:
        for r in lines:
            w = l['y0'] - r['y0']
            if not (0.48 < w < 0.72) or abs(l['angle'] - r['angle']) > 0.12:
                continue
            if not (l['y0'] > -0.05 and r['y0'] < 0.05):
                continue
            score = min(l['support'], r['support']) - 300 * abs(w - LANE_WIDTH)
            if best is None or score > best:
                best, left, right = score, l, r
    out = {'lines': [{k: round(v, 4) for k, v in L.items()} for L in lines], 'left': left, 'right': right}
    if left:
        out['center'] = (left['y0'] + right['y0']) / 2
        out['heading'] = (left['angle'] + right['angle']) / 2
        out['width'] = left['y0'] - right['y0']
        out['source'] = 'both'
    return out, b, m


def debug_image(img, res, b, m):
    view = b.copy()
    view[m > 0] = (0, 255, 255)
    for L in res['lines']:
        col = (0, 255, 0) if L in (res.get('left'), res.get('right')) else (0, 120, 255)
        for x in (X_MIN, X_MAX):
            pass
        pts = []
        for x in (X_MIN, X_MAX):
            y = L['y0'] + x * math.tan(L['angle'])
            pts.append((int((Y_MAX - y) / RES), int((X_MAX - x) / RES)))
        cv2.line(view, pts[0], pts[1], col, 2)
    if 'center' in res:
        c = int((Y_MAX - res['center']) / RES)
        cv2.line(view, (c, 0), (c, view.shape[0] - 1), (255, 0, 255), 1)
    cv2.line(view, (int(Y_MAX / RES), 0), (int(Y_MAX / RES), view.shape[0] - 1), (255, 255, 255), 1)
    view = cv2.resize(view, (view.shape[1] * 3, view.shape[0] * 3), interpolation=cv2.INTER_NEAREST)
    small = cv2.resize(img, (int(view.shape[0] * img.shape[1] / img.shape[0]), view.shape[0]))
    txt = 'center %+.1f cm  heading %+.1f deg  width %.1f cm' % (res['center'] * 100, math.degrees(res['heading']), res['width'] * 100) if 'center' in res else 'no lane'
    out = np.hstack([small, view])
    cv2.putText(out, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
    return out


if __name__ == '__main__':
    if '--live' in sys.argv:
        cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, W0)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H0)
        for _ in range(15):
            ok, img = cap.read()
        cap.release()
        if not ok:
            sys.exit('no camera frame')
    else:
        img = cv2.imread(sys.argv[1])
    res, b, m = detect(img)
    out = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else '/tmp/lane_debug.jpg'
    cv2.imwrite(out, debug_image(img, res, b, m))
    show = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items() if k not in ('left', 'right')}
    print(json.dumps(show))

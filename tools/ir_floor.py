#!/usr/bin/env python3
import argparse, os, json
import cv2, numpy as np

CFG = dict(floors=4,
           floor_h_frac=None,
           hot_delta=45,
           core=200,
           min_area=12,
           floor_cm=[0, 7.8, 15.3, 22.5, 31.7],
           calib=dict(top=18, s=9.75, L=8, R=232))

def overlay_mask(img):
    b, g, r = [img[..., i].astype(int) for i in range(3)]
    red = (r > 170) & (g < 90) & (b < 110) & (r - b > 90)
    green = (g > 150) & (r < 120) & (b < 140)
    m = (red | green).astype(np.uint8)
    return cv2.dilate(m, np.ones((5, 5), np.uint8)) > 0, m > 0

def strongest_step(profile, lo, hi, sign):
    d = np.diff(profile)
    seg = d[lo:hi] * sign
    i = int(np.argmax(seg))
    return lo + i + 1, float(seg[i])

def building(gray):
    H, W = gray.shape
    sm = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 3)
    colp = sm[H // 4: 3 * H // 4].mean(0)
    L, sl = strongest_step(colp, 2, W // 3, +1)
    R, sr = strongest_step(colp, 2 * W // 3, W - 3, -1)
    rowp = np.median(sm[:, L + 5:R - 5], axis=1)
    T, st = strongest_step(np.abs(np.gradient(rowp)) * 0 + rowp, 3, int(H * .4), +1)
    T2, st2 = strongest_step(rowp, 3, int(H * .4), -1)
    if st2 > st: T, st = T2, st2
    B, sb = strongest_step(rowp, int(H * .7), H - 3, -1)
    B2, sb2 = strongest_step(rowp, int(H * .7), H - 3, +1)
    if sb2 > sb: B, sb = B2, sb2
    edge = dict(L=round(sl, 1), R=round(sr, 1), T=round(st, 1), B=round(sb, 1))
    c = CFG.get('calib')
    if c:
        top, s, hcm = c['top'], c['s'], CFG['floor_cm']
        cuts = [top + (hcm[-1] - h) * s for h in reversed(hcm)]
        return dict(L=c['L'], R=c['R'], T=int(top), B=int(min(H, cuts[-1])), cuts=[round(y, 1) for y in cuts],
                    bottom_seen=False, roof_detected=int(T), edge=edge)
    bottom_seen = sb > 6
    return dict(L=L, R=R, T=T, B=B if bottom_seen else H, bottom_seen=bottom_seen, edge=edge)

def hot_spots(gray, masks, box):
    mask, thin = masks
    L, R, T, B = box['L'], box['R'], box['T'], box['B']
    H = gray.shape[0]
    inside = np.zeros_like(gray, bool); inside[T:B, L:R] = True
    ref = float(np.median(gray[inside & ~mask]))
    filled = cv2.inpaint(gray, mask.astype(np.uint8), 3, cv2.INPAINT_TELEA)
    thr = max(ref + CFG['hot_delta'], CFG['core'])
    hot = ((filled > thr) | ((gray > thr) & ~thin)) & inside
    if LIDAR is not None and LIDAR.shape == hot.shape:
        hot &= ~LIDAR
    hot = cv2.morphologyEx(hot.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(hot)
    out = []
    for i in range(1, n):
        if st[i][4] < CFG['min_area']:
            continue
        if st[i][1] + st[i][3] >= H - 2 and st[i][1] > H * .75:
            continue
        x, y, w, h = [int(v) for v in st[i][:4]]
        peak = int(filled[lab == i].max())
        out.append(dict(x=x, y=y, w=w, h=h, cx=float(cen[i][0]), cy=float(cen[i][1]), area=int(st[i][4]), peak=peak))
    return out, ref

LIDAR_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ir_lidar_mask.png')
LIDAR = cv2.imread(LIDAR_FILE, 0) > 0 if os.path.exists(LIDAR_FILE) else None

def make_lidar_mask(paths):
    grays = []
    for p in paths:
        img = cv2.imread(p)
        mask, _ = overlay_mask(img)
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        grays.append(cv2.inpaint(g, mask.astype(np.uint8), 3, cv2.INPAINT_TELEA) > 120)
    H, W = grays[0].shape
    m = (np.mean(grays, 0) >= .7).astype(np.uint8)
    m[:int(H * .65)] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    keep = np.zeros_like(m)
    for i in range(1, n):
        if st[i][1] + st[i][3] >= H - 1:
            keep[lab == i] = 255
    keep = cv2.dilate(keep, np.ones((5, 5), np.uint8))
    cv2.imwrite(LIDAR_FILE, keep)
    print('lidar mask: %d px, top row %d -> %s' % ((keep > 0).sum(), np.where(keep.any(1))[0].min(), LIDAR_FILE))

def floor_of(cy, box, H):
    n = CFG['floors']
    if box.get('cuts'):
        k = sum(cy >= y for y in box['cuts'][1:-1])
        return n - k, (box['cuts'][-1] - box['cuts'][0]) / n
    if box.get('fh'):
        fh = box['fh']
    elif box['bottom_seen'] or not CFG['floor_h_frac']:
        fh = (box['B'] - box['T']) / n
    else:
        fh = CFG['floor_h_frac'] * H
    k = int((cy - box['T']) // fh)
    return max(1, min(n, n - k)), fh

def run(path, outdir):
    img = cv2.imread(path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    mask = overlay_mask(img)
    box = building(gray)
    spots, ref = hot_spots(gray, mask, box)
    floors = sorted({floor_of(s['cy'], box, H)[0] for s in spots})
    fh = floor_of(0, box, H)[1]
    vis = cv2.resize(img, (W * 2, H * 2), interpolation=cv2.INTER_NEAREST)
    S = 2
    cv2.rectangle(vis, (box['L'] * S, box['T'] * S), (box['R'] * S, min(box['B'], H - 1) * S), (255, 255, 0), 2)
    cuts = box.get('cuts') or [box['T'] + k * fh for k in range(CFG['floors'] + 1)]
    for k in range(1, CFG['floors']):
        y = int(cuts[k] * S)
        if y < H * S:
            cv2.line(vis, (box['L'] * S, y), (box['R'] * S, y), (200, 200, 0), 1)
    for k in range(CFG['floors']):
        y = int(min((cuts[k] + cuts[k + 1]) / 2, (cuts[k] + H) / 2) * S)
        if y < H * S:
            cv2.putText(vis, '%dF' % (CFG['floors'] - k), (box['L'] * S + 4, y), 0, .6, (255, 255, 0), 2)
    per = {}
    for s in spots:
        f = floor_of(s['cy'], box, H)[0]
        x0, y0, x1, y1 = per.get(f, (9999, 9999, -1, -1))
        per[f] = (min(x0, s['x']), min(y0, s['y']), max(x1, s['x'] + s['w']), max(y1, s['y'] + s['h']))
    for f, (x0, y0, x1, y1) in per.items():
        cv2.rectangle(vis, (x0 * S - 6, y0 * S - 6), (x1 * S + 6, y1 * S + 6), (0, 255, 0), 2)
        cv2.putText(vis, '%dF HOT' % f, (x1 * S + 10, (y0 + y1) * S // 2 + 6), 0, .6, (0, 255, 0), 2)
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, 'floor_' + os.path.basename(path))
    cv2.imwrite(out, vis)
    text = ('D大楼在 %s 处发现高温情况。' % '、'.join('%d 楼' % f for f in floors)) if floors else 'D大楼未发现高温情况。'
    print(json.dumps(dict(file=os.path.basename(path), box=box, floor_h=round(fh, 1), ref=ref,
                          spots=[dict(cx=round(s['cx']), cy=round(s['cy']), area=s['area'], peak=s['peak'],
                                      floor=floor_of(s['cy'], box, H)[0]) for s in spots],
                          text=text), ensure_ascii=False))

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('images', nargs='+')
    ap.add_argument('--out', default='ir_floor_out')
    ap.add_argument('--floor-h', type=float, help='floor height as a fraction of image height')
    ap.add_argument('--make-lidar-mask', action='store_true', help='build ir_lidar_mask.png from these shots and exit')
    ap.add_argument('--top', type=float, help="override calib top (y of the building print's top edge)")
    a = ap.parse_args()
    if a.top is not None:
        CFG['calib']['top'] = a.top
    if a.make_lidar_mask:
        make_lidar_mask(a.images)
        raise SystemExit
    if a.floor_h:
        CFG['floor_h_frac'] = a.floor_h
    for p in a.images:
        run(p, a.out)

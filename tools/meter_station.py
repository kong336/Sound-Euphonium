#!/usr/bin/env python3
import os, sys, re, json, time
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.dirname(HERE)
NUM = re.compile(r'\d+(?:\.\d+)?')


def _num(t):
    t = t.replace(',', '.').replace(' ', '').replace('O', '0').replace('o', '0')
    m = NUM.search(t)
    return m.group(0) if m else None


def decimal_index(crop):
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    n, _, st, _ = cv2.connectedComponentsWithStats(bw, 8)
    comps = [tuple(int(v) for v in st[i]) for i in range(1, n)]
    tall = [c for c in comps if c[3] > 0.45 * crop.shape[0]]
    if not tall:
        return None
    H = np.median([c[3] for c in tall]); base = np.median([c[1] + c[3] for c in tall])
    segs = [c for c in comps if c[3] > 0.25 * H and c[3] < 1.5 * H and c[2] < 1.5 * H]
    xs = sorted((c[0], c[0] + c[2]) for c in segs)
    groups = []
    for a, b in xs:
        if groups and a <= groups[-1][1] + 0.08 * H:
            groups[-1][1] = max(groups[-1][1], b)
        else:
            groups.append([a, b])
    if len(groups) < 2:
        return None
    gb = cv2.GaussianBlur(g, (5, 5), 0).astype(float)
    bg = float(np.median(gb[bw == 0])) if (bw == 0).any() else 255.
    y0, y1 = int(base - 0.18 * H), int(min(g.shape[0], base + 0.06 * H))
    score = []
    for (a0, a1), (b0, b1) in zip(groups, groups[1:]):
        x0, x1 = int(a1 + 0.02 * H), int(b0 - 0.02 * H)
        win = gb[max(0, y0):y1, max(0, x0):max(x0 + 1, x1)]
        score.append(bg - win.min() if win.size else 0.)
    k = int(np.argmax(score))
    rest = sorted(score)[-2] if len(score) > 1 else 0.
    if score[k] < 20 or score[k] < 1.6 * max(rest, 1.):
        return None
    return len(groups) - 1 - k


def read_kwh(img):
    import fire_plate as fp
    texts = fp.read_text(img)
    cands = [(t, p, b) for t, p, b in texts if _num(t) and len(re.sub(r'\D', '', t)) >= 2]
    if not cands:
        return None
    unit = [b for t, p, b in texts if 'kw' in t.lower() or 'wh' in t.lower() or 'kv' in t.lower()]
    if unit:
        ux, uy = np.mean(unit[0], 0)
        t, p, box = min(cands, key=lambda c: np.hypot(*(np.mean(c[2], 0) - [ux, uy])))
        if np.hypot(*(np.mean(box, 0) - [ux, uy])) > 4 * np.ptp(np.array(box)[:, 1]):
            return None
    else:
        cands = [c for c in cands if len(re.sub(r'\D', '', c[0])) >= 3]
        if not cands:
            return None
        t, p, box = max(cands, key=lambda c: (np.ptp(np.array(c[2])[:, 1]), c[1]))
    b = np.array(box); x1, y1 = b.min(0).astype(int); x2, y2 = b.max(0).astype(int)
    mx, my = int(0.10 * (x2 - x1)), int(0.20 * (y2 - y1))
    crop = img[max(0, y1 - my):y2 + my, max(0, x1 - mx):x2 + mx]
    votes = {}
    for k, mode in ((1, 'raw'), (2, 'raw'), (2, 'inv'), (3, 'raw'), (3, 'gray')):
        z = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC) if k > 1 else crop
        if mode != 'raw':
            g = cv2.cvtColor(z, cv2.COLOR_BGR2GRAY)
            z = cv2.cvtColor(255 - g if mode == 'inv' else g, cv2.COLOR_GRAY2BGR)
        for t2, p2, _ in fp.read_text(z, cls=False):
            n = _num(t2)
            if n:
                v = votes.setdefault(n.replace('.', ''), [0, 0., []])
                v[0] += 1; v[1] += p2; v[2].append(n)
    n0 = _num(t)
    votes.setdefault(n0.replace('.', ''), [0, 0., []])
    votes[n0.replace('.', '')][0] += 1; votes[n0.replace('.', '')][2].append(n0)
    digits, (cnt, _, forms) = max(votes.items(), key=lambda kv: (kv[1][0], kv[1][1]))
    dotted = [f for f in forms if '.' in f]
    if dotted:
        value = max(set(dotted), key=dotted.count)
        src = 'ocr'
    else:
        k = decimal_index(cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC))
        value = digits if not k or k >= len(digits) else digits[:-k] + '.' + digits[-k:]
        src = 'blob' if k else 'none'
    return dict(kwh=value, digits=digits, votes={k: v[0] for k, v in votes.items()}, point=src, box=[int(x1), int(y1), int(x2), int(y2)])


def read_dial(img):
    d = _read_dial_geom(img)
    if d is None:
        return None
    r9 = _read_9011(img)
    if r9 and r9.get('ok') and r9.get('t') is not None and -31 <= r9['t'] <= 51 and r9.get('h') is not None and -1 <= r9['h'] <= 101 \
            and abs(r9['t'] - d['temp']) <= 3 and abs(r9['h'] - d['humidity']) <= 8:
        d.update(temp=int(round(r9['t'])), humidity=int(round(min(100, max(0, r9['h'])))), src='9011', own=(d['temp'], d['humidity']))
    else:
        d['src'] = 'own'; d['r9'] = r9 and (r9.get('t'), r9.get('h'))
    return d


def _read_9011(img, timeout=12):
    import subprocess, tempfile, cv2
    vend = os.path.join(ROOT, 'vendor_cv'); cli = os.path.join(ROOT, 'tools', 'meter9011_cli.py')
    if not (os.path.isdir(vend) and os.path.exists(cli)):
        return None
    fd, tmp = tempfile.mkstemp(suffix='.png', prefix='m9011_'); os.close(fd)
    try:
        cv2.imwrite(tmp, img)
        env = dict(os.environ, PYTHONPATH=vend, OMP_NUM_THREADS='2')
        out = subprocess.run(['python3', cli, tmp], capture_output=True, text=True, timeout=timeout, env=env).stdout
        line = [l for l in out.splitlines() if l.startswith('{')]
        return json.loads(line[-1]) if line else None
    except Exception:
        return None
    finally:
        try: os.remove(tmp)
        except OSError: pass


def _read_dial_geom(img):
    import meter_read3 as M
    p5 = os.path.join(ROOT, 'config/meter_calib5.json')
    if os.path.exists(p5):
        try:
            import meter_read5 as M5
            m = M5.measure(img, 'arc')
            if m is not None and m['cq'] >= 0.65:
                t, h = M5.apply(json.load(open(p5)), m)
                return dict(temp=int(round(t)), humidity=int(round(h)), m=m)
        except Exception:
            pass
    p4 = os.path.join(ROOT, 'config/meter_calib4.json')
    if os.path.exists(p4):
        try:
            import meter_read4 as M4
            m = M4.measure(img)
            if m is not None and m['cq'] >= 0.65:
                t, h = M4.apply(json.load(open(p4)), m)
                return dict(temp=int(round(t)), humidity=int(round(h)), m=m)
        except Exception:
            pass
    m = M.measure(img)
    if m is None:
        return None
    cal = json.load(open(os.path.join(ROOT, 'config/meter_calib.json')))
    t, h = M.apply(cal, m)
    return dict(temp=round(t), humidity=int(round(h)), m=m)


def read(img):
    k = read_kwh(img)
    d = read_dial(img)
    parts = []
    s = '电表读数为%skWh' % (k['kwh'] if k else '未识别')
    if d:
        s += '+温度%d度、湿度%d%%' % (d['temp'], d['humidity'])
    else:
        s += '+温湿度未识别'
    return dict(kwh=k, dial={kk: v for kk, v in (d or {}).items() if kk != 'm'}, sentence=s, _m=(d or {}).get('m'))


def draw(img, r, path):
    v = img.copy()
    if r['kwh']:
        x1, y1, x2, y2 = r['kwh']['box']
        cv2.rectangle(v, (x1, y1), (x2, y2), (0, 0, 255), 3)
        cv2.putText(v, '%s kWh' % r['kwh']['kwh'], (x1, max(30, y1 - 10)), 0, 1.1, (0, 0, 255), 3)
    if r.get('_m'):
        m = r['_m']; x, y, rr = m['dial']
        A = np.r_[np.array(m['A']), [[0, 0, 1]]] if 'A' in m else np.eye(3)
        Ai = np.linalg.inv(A)
        to_img = lambda p: (Ai @ [p[0], p[1], 1])[:2]
        ip = lambda p: (int(round(float(p[0]))), int(round(float(p[1]))))
        cv2.circle(v, (x, y), rr, (0, 255, 0), 2)
        t, h = r['dial']['temp'], r['dial']['humidity']
        for (cx, cy), a, L, w, col, name, val in ((m['hub'], m['t_ang'], 0.8 * rr, 0.07 * rr, (0, 0, 255), 'TEMP', '%dC' % t),
                                                   (m['small'], m['h_ang'], 0.3 * rr, 0.06 * rr, (255, 0, 0), 'HUM', '%d%%' % h)):
            ca, sa = np.cos(np.radians(a)), np.sin(np.radians(a))
            tip = (cx + L * ca, cy + L * sa); back = (cx - 0.15 * L * ca, cy - 0.15 * L * sa)
            corners = [to_img((px + k * w * -sa, py + k * w * ca)) for (px, py) in (back, tip) for k in (-1, 1)]
            xs = [c[0] for c in corners]; ys = [c[1] for c in corners]
            b0, b1 = ip((min(xs), min(ys))), ip((max(xs), max(ys)))
            cv2.rectangle(v, b0, b1, col, 2)
            cv2.line(v, ip(to_img((cx, cy))), ip(to_img(tip)), col, 3)
            cv2.circle(v, ip(to_img((cx, cy))), 5, col, -1)
            cv2.putText(v, '%s needle %s' % (name, val), (b0[0], max(18, b0[1] - 6)), 0, 0.6, col, 2)
        cv2.putText(v, 'T %d C  H %d%%' % (t, h), (max(0, x - rr), max(30, y - rr - 15)), 0, 1.1, (0, 160, 0), 3)
        c0, c1 = max(0, x - int(1.25 * rr)), max(0, y - int(1.25 * rr))
        crop = v[c1:y + int(1.25 * rr), c0:x + int(1.25 * rr)]
        if crop.size:
            S = min(3.0, 0.42 * v.shape[0] / max(1, crop.shape[0]))
            big = cv2.resize(crop, None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC)
            big = cv2.copyMakeBorder(big, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(0, 255, 255))
            hh, ww = big.shape[:2]
            v[10:10 + hh, 10:10 + ww] = big[:v.shape[0] - 10, :v.shape[1] - 10]
    cv2.imwrite(path, v)


if __name__ == '__main__':
    a = sys.argv[1:]
    dbg = a[a.index('--debug') + 1] if '--debug' in a else None
    for f in [x for x in a if x.lower().endswith(('.jpg', '.png')) and x != dbg]:
        img = cv2.imread(f); t = time.time()
        r = read(img)
        if dbg:
            os.makedirs(dbg, exist_ok=True); draw(img, r, os.path.join(dbg, os.path.basename(f)))
        print(json.dumps(dict(file=os.path.basename(f), sentence=r['sentence'], kwh=r['kwh'] and {k: r['kwh'][k] for k in ('kwh', 'votes', 'point')},
                              seconds=round(time.time() - t, 2)), ensure_ascii=False), flush=True)

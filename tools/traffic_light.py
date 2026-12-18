#!/usr/bin/env python3
import json, os, sys, time
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, 'models/traffic_light.onnx')
CONF = {'R': 0.35, 'Y': 0.30, 'G': 0.40}
COL = {'R': (0, 0, 255), 'Y': (0, 215, 255), 'G': (0, 200, 0)}
NAME = {'R': 'RED', 'Y': 'YELLOW', 'G': 'GREEN', 'unknown': 'UNKNOWN'}
_m = {}


def model():
    if 'm' not in _m:
        from ultralytics import YOLO
        _m['m'] = YOLO(MODEL, task='detect')
    return _m['m']


def look(path, out=None):
    t0 = time.time()
    img = cv2.imread(path)
    if img is None:
        return dict(state='unknown', error='no image', image=path)
    r = model().predict(img, imgsz=640, conf=0.15, verbose=False)[0]
    dets, low = [], []
    for b in r.boxes:
        c = r.names[int(b.cls[0])]
        d = dict(cls=c, conf=round(float(b.conf[0]), 3), box=[int(v) for v in b.xyxy[0]])
        (dets if d['conf'] >= CONF.get(c, 0.4) else low).append(d)
    cs = {d['cls'] for d in dets}
    state = 'R' if 'R' in cs else 'Y' if 'Y' in cs else 'G' if 'G' in cs else 'unknown'
    best = max([d for d in dets if d['cls'] == state], key=lambda d: d['conf'], default=None)
    res = dict(state=state, conf=best['conf'] if best else 0.0, dets=dets, low=low, image=path,
               seconds=round(time.time() - t0, 2))
    if out:
        v = img.copy()
        for d in low:
            x1, y1, x2, y2 = d['box']
            cv2.rectangle(v, (x1, y1), (x2, y2), (128, 128, 128), 1)
        for d in dets:
            x1, y1, x2, y2 = d['box']
            c = COL.get(d['cls'], (255, 255, 255))
            cv2.rectangle(v, (x1, y1), (x2, y2), c, 4)
            lab = '%s %.2f' % (NAME.get(d['cls'], d['cls']), d['conf'])
            (tw, th), _ = cv2.getTextSize(lab, 0, 0.9, 2)
            ty = y2 + th + 12 if y1 < th + 14 else y1 - 8
            cv2.rectangle(v, (x1, ty - th - 8), (x1 + tw + 10, ty + 6), c, -1)
            cv2.putText(v, lab, (x1 + 5, ty), 0, 0.9, (0, 0, 0), 2)
        head = 'TRAFFIC LIGHT: %s' % NAME[state] + (' %.2f' % best['conf'] if best else '')
        hc = COL.get(state, (200, 200, 200))
        H = v.shape[0]
        cv2.rectangle(v, (0, H - 56), (v.shape[1], H), (0, 0, 0), -1)
        cv2.putText(v, head, (16, H - 16), 0, 1.3, hc, 3)
        os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
        cv2.imwrite(out, v)
        res['result_image'] = out
    return res


def main():
    if sys.argv[1:] == ['--serve']:
        import contextlib, numpy as np
        with contextlib.redirect_stdout(sys.stderr):
            model().predict(np.zeros((480, 640, 3), np.uint8), imgsz=640, verbose=False)
        print(json.dumps(dict(ready=True)), flush=True)
        for line in sys.stdin:
            try:
                j = json.loads(line)
                with contextlib.redirect_stdout(sys.stderr):
                    r = look(j['image'], j.get('out'))
                print(json.dumps(r), flush=True)
            except Exception as e:
                print(json.dumps(dict(state='unknown', error=str(e))), flush=True)
        return
    for p in sys.argv[1:]:
        print(json.dumps(look(p, '/tmp/tl_' + os.path.basename(p))))


if __name__ == '__main__':
    main()

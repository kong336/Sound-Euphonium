#!/usr/bin/env python3
import os, sys, json
import numpy as np, cv2


def person_dist(depth, box, W, H):
    dh, dw = depth.shape[:2]
    sx, sy = dw / float(W), dh / float(H)
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    u0, u1 = int((x1 + .3 * bw) * sx), int((x2 - .3 * bw) * sx) + 1
    v0, v1 = int((y1 + .15 * bh) * sy), int((y2 - .15 * bh) * sy) + 1
    roi = depth[max(0, v0):min(dh, v1), max(0, u0):min(dw, u1)].astype(np.float32)
    z = roi[(roi > 150) & (roi < 8000)]
    if z.size < max(6, .15 * roi.size):
        return None
    return round(float(np.percentile(z, 25)) / 1000.0, 3)


def main():
    A = sys.argv[1:]
    d = A[0]
    prefix = A[A.index('--prefix') + 1] if '--prefix' in A else '_t1_'
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    os.environ.setdefault('YOLO_OFFLINE', 'True')
    import vision_worker as vw
    rows = [json.loads(l) for l in open(os.path.join(d, 'index.jsonl'), encoding='utf-8')]
    rows = [r for r in rows if prefix in r['file']]
    for r in rows:
        img = cv2.imread(os.path.join(d, r['file']))
        dep = cv2.imread(os.path.join(d, r['depth']), -1) if r.get('depth') else None
        if img is None:
            continue
        H, W = img.shape[:2]
        keep, low = vw.detect('people', img)
        for p in keep + low:
            if p['conf'] < .4:
                continue
            x1, y1, x2, y2 = p['box']
            f, _ = vw.floor_point((x1 + x2) / 2., y2, W, H)
            print(json.dumps(dict(file=r['file'], cls=p['cls'], conf=p['conf'], h=p['h'],
                                  dist=person_dist(dep, p['box'], W, H) if dep is not None else 'no_depth',
                                  floor_fwd=round(f, 2),
                                  box=p['box']), ensure_ascii=False), file=sys.__stdout__, flush=True)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
import os, sys, re, json, time
os.environ.setdefault('YOLO_AUTOINSTALL', 'False'); os.environ.setdefault('YOLO_OFFLINE', 'True')
import numpy as np, cv2
for _a, _t in (('int', int), ('float', float), ('bool', bool), ('object', object)):
    if _a not in np.__dict__:
        setattr(np, _a, _t)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SENIOR = os.path.join(ROOT, 'workspace/src/OrbbecSDK_ROS/script/shijue/exported_models')
OCR_ROOT = os.path.join(ROOT, 'ocr_models/whl')
CFG = dict(fire_conf=0.675, weak_fire=0.5, word_conf=0.4, facade_min=0.5)


def facade_frac(img, box, grow=0.6):
    x1, y1, x2, y2 = box; w, h = x2 - x1, y2 - y1; H, W = img.shape[:2]
    X1, Y1, X2, Y2 = max(0, int(x1 - grow * w)), max(0, int(y1 - grow * h)), min(W, int(x2 + grow * w)), min(H, int(y2 + grow * h))
    roi = img[Y1:Y2, X1:X2]
    if roi.size == 0: return 1.0
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    m = np.ones(roi.shape[:2], bool); m[max(0, y1 - Y1):y2 - Y1, max(0, x1 - X1):x2 - X1] = False
    fac = (hsv[..., 1] < 60) & (hsv[..., 2] > 110)
    return float(fac[m].mean()) if m.any() else 1.0
PROV = '京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼'
PLATE = re.compile('[一-鿿][A-Z][A-Z0-9]{5,6}')
_m = {}


def fire_model():
    if 'fire' not in _m:
        from ultralytics import YOLO
        _m['fire'] = YOLO(os.path.join(SENIOR, 'fire_detection2.onnx'), task='detect')
    return _m['fire']


def ocr():
    if 'ocr' not in _m:
        import logging
        from paddleocr import PaddleOCR
        logging.getLogger('ppocr').setLevel(logging.ERROR)
        _m['ocr'] = PaddleOCR(use_angle_cls=True, lang='ch', enable_mkldnn=False, use_gpu=False, show_log=False,
                              det_model_dir=os.path.join(OCR_ROOT, 'det/ch/ch_PP-OCRv3_det_infer'),
                              rec_model_dir=os.path.join(OCR_ROOT, 'rec/ch/ch_PP-OCRv3_rec_infer'),
                              cls_model_dir=os.path.join(OCR_ROOT, 'cls/ch_ppocr_mobile_v2.0_cls_infer'))
    return _m['ocr']


def read_text(bgr, cls=True):
    out = []
    res = ocr().ocr(np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), cls=cls)
    for line in (res[0] if res and res[0] else []):
        if line and len(line) >= 2 and isinstance(line[1], (list, tuple)):
            out.append((str(line[1][0]).strip(), float(line[1][1]), line[0]))
    return out


def fire(img):
    r = fire_model().predict(img, conf=min(CFG['weak_fire'], CFG['word_conf']), iou=0.3, verbose=False)[0]
    fires, weak, words = [], [], []
    for b in r.boxes:
        x1, y1, x2, y2 = [int(v) for v in b.xyxy[0]]
        c, p = int(b.cls[0]), float(b.conf[0])
        if c == 0 and p >= CFG['fire_conf']:
            fires.append(dict(box=[x1, y1, x2, y2], conf=round(p, 3)))
        elif c == 0 and p >= CFG['weak_fire']:
            weak.append(dict(box=[x1, y1, x2, y2], conf=round(p, 3), weak=True))
        elif c == 1 and p >= CFG['word_conf']:
            words.append(dict(box=[x1, y1, x2, y2], conf=round(p, 3)))
    if fires:
        hs = sorted(f['box'][3] - f['box'][1] for f in fires)[len(fires) // 2]
        ctr = lambda b: ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)
        for w in weak:
            cx, cy = ctr(w['box'])
            if min(((cx - ctr(f['box'])[0]) ** 2 + (cy - ctr(f['box'])[1]) ** 2) ** .5 for f in fires) <= 3 * hs:
                fires.append(w)
    for f in fires: f['facade'] = round(facade_frac(img, f['box']), 2)
    fires = [f for f in fires if f['facade'] >= CFG.get('facade_min', 0.5)]
    cands = []
    for w in sorted(words, key=lambda w: -w['conf']):
        x1, y1, x2, y2 = w['box']
        pad = max(2, int(0.08 * max(x2 - x1, y2 - y1)))
        roi = img[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad]
        if roi.size:
            if roi.shape[0] < 60:
                roi = cv2.resize(roi, None, fx=60.0 / roi.shape[0], fy=60.0 / roi.shape[0], interpolation=cv2.INTER_CUBIC)
            cands += [(re.sub(r'\s+', '', t), (x1 + x2) / 2.0) for t, p, _ in read_text(roi) if t]
    if not any('大厦' in t for t, _ in cands):
        cands += [(re.sub(r'\s+', '', t), sum(q[0] for q in b) / 4.0) for t, p, b in read_text(img) if t]
    name = None
    fx = np.mean([(f['box'][0] + f['box'][2]) / 2.0 for f in fires]) if fires else img.shape[1] / 2.0
    daxia = [(t, x) for t, x in cands if '大厦' in t]
    if daxia:
        t = min(daxia, key=lambda c: abs(c[1] - fx))[0]
        name = t[:t.index('大厦') + 2]
    elif cands:
        name = max(cands, key=lambda c: len(c[0]))[0]
    cands = [t for t, _ in cands]
    n = len(fires)
    sentence = '%s发现火灾隐患%d个' % (name if name and name.endswith('大厦') else (name or '') + ('大厦' if name else '未识别大厦'), n)
    return dict(fires=fires, words=words, name=name, ocr=cands, count=n, sentence=sentence)


def plate(img, lot=1):
    texts = read_text(img, cls=False)
    found = []
    for t, p, box in texts:
        s = re.sub(r'[^0-9A-Za-z一-鿿]', '', t).upper()
        m = PLATE.search(s)
        if m:
            f = dict(plate=m.group(0), conf=round(p, 3), raw=t, box=[[int(a) for a in q] for q in box])
            b = np.array(box); x1, y1 = b.min(0).astype(int); x2, y2 = b.max(0).astype(int)
            mx, my = int(0.08 * (x2 - x1)), int(0.25 * (y2 - y1))
            crop = img[max(0, y1 - my):y2 + my, max(0, x1 - mx):x2 + mx]
            if crop.size:
                votes = {f['plate']: [1, f['conf']]}
                for k, mode in ((2, 'raw'), (2, 'inv'), (2, 'clahe'), (3, 'raw'), (3, 'inv'), (4, 'raw')):
                    z = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
                    if mode != 'raw':
                        g = 255 - cv2.cvtColor(z, cv2.COLOR_BGR2GRAY)
                        if mode == 'clahe':
                            g = cv2.createCLAHE(2.0, (8, 8)).apply(g)
                        z = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
                    for t2, p2, _ in read_text(z, cls=False):
                        m2 = PLATE.search(re.sub(r'[^0-9A-Za-z一-鿿]', '', t2).upper())
                        if m2:
                            v = votes.setdefault(m2.group(0), [0, 0.])
                            v[0] += 1; v[1] += p2
                best = max(votes.items(), key=lambda kv: (kv[1][0], kv[1][1]))
                f.update(plate=best[0], votes={k: v[0] for k, v in votes.items()})
            found.append(f)
    W = img.shape[1]
    found.sort(key=lambda f: abs(sum(q[0] for q in f['box']) / 4.0 - W / 2.0))
    best = found[0]['plate'] if found else None
    return dict(plates=found, plate=best, ocr=[t for t, _, _ in texts],
                sentence='%d号停车场车牌号为%s' % (lot, best) if best else '%d号停车场未识别到车牌' % lot)


def draw(img, kind, r, path):
    v = img.copy()
    if kind == 'fire':
        for f in r['fires']:
            x1, y1, x2, y2 = f['box']; cv2.rectangle(v, (x1, y1), (x2, y2), (0, 0, 255), 3)
        for w in r['words']:
            x1, y1, x2, y2 = w['box']; cv2.rectangle(v, (x1, y1), (x2, y2), (255, 0, 0), 3)
        cv2.putText(v, 'fire %d' % r['count'], (20, 50), 0, 1.5, (0, 0, 255), 3)
    else:
        for f in r['plates']:
            pts = np.array(f['box'], np.int32); cv2.polylines(v, [pts], True, (0, 200, 0), 3)
    cv2.imwrite(path, v)


if __name__ == '__main__':
    a = sys.argv[1:]
    kind = a[0]
    dbg = a[a.index('--debug') + 1] if '--debug' in a else None
    for f in [x for x in a[1:] if x.lower().endswith(('.jpg', '.png')) and x != dbg]:
        img = cv2.imread(f)
        t = time.time()
        r = fire(img) if kind == 'fire' else plate(img)
        r['file'], r['seconds'] = os.path.basename(f), round(time.time() - t, 2)
        if dbg:
            os.makedirs(dbg, exist_ok=True); draw(img, kind, r, os.path.join(dbg, os.path.basename(f)))
        print(json.dumps({k: r[k] for k in ('file', 'sentence', 'count', 'name', 'plate', 'ocr', 'seconds') if k in r}, ensure_ascii=False), flush=True)

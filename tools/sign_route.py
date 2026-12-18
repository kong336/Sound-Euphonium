#!/usr/bin/env python3
import os, sys, json
os.environ.setdefault('YOLO_AUTOINSTALL', 'False'); os.environ.setdefault('YOLO_OFFLINE', 'True')
import numpy as np, cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, 'workspace/src/OrbbecSDK_ROS/script/shijue/exported_models/traffic_sign.onnx')
CFG = dict(conf=0.30, center=(0.22, 0.78), facing=0.62, min_h=0.06)
try:
    CFG.update(json.load(open(os.path.join(ROOT, 'config/vision.json'))).get('sign', {}))
except Exception:
    pass


def red_mask(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m = (((hsv[..., 0] <= 10) | (hsv[..., 0] >= 165)) & (hsv[..., 1] >= 80) & (hsv[..., 2] >= 50)).astype(np.uint8) * 255
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)


def red_blobs(img):
    H, W = img.shape[:2]
    m = red_mask(img)
    n, _, st, _ = cv2.connectedComponentsWithStats(m, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if h < CFG['min_h'] * H or a < 300:
            continue
        if y + h < CFG.get('red_min_bottom', 0.5) * H:
            continue
        fill = a / float(w * h)
        if 0.15 <= fill <= 0.75:
            out.append((x, y, x + w, y + h, 0.0))
    return out


_MODEL = []


def gamma(img, g):
    return cv2.LUT(img, (np.linspace(0, 1, 256) ** g * 255).astype(np.uint8))


def model_boxes(img, conf, red_min):
    if not _MODEL:
        from ultralytics import YOLO
        _MODEL.append(YOLO(MODEL, task='detect'))
    r = _MODEL[0].predict(img, imgsz=960, conf=conf, verbose=False)[0]
    out = []
    for b in r.boxes:
        x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
        crop = img[max(0, y1):y2, max(0, x1):x2]
        if crop.size and red_mask(crop).mean() / 255 > red_min:
            out.append((x1, y1, x2, y2, float(b.conf[0])))
    return out


def detect(img):
    boxes = []; src = 'model'
    try:
        boxes = model_boxes(img, CFG['conf'], 0.08)
        if not boxes:
            boxes = model_boxes(gamma(img, 3.0), CFG.get('dark_conf', 0.25), 0.05); src = 'model_dark'
    except Exception as e:
        print(json.dumps({'warn': 'detector: %s' % e}), file=sys.stderr)
    if not boxes:
        boxes, src = [tuple(int(v) for v in b[:4]) + (0.0,) for b in red_blobs(img)], 'red'
    return boxes, src


def decide(img):
    H, W = img.shape[:2]
    boxes, src = detect(img)
    best = None
    for (x1, y1, x2, y2, c) in boxes:
        cx, w, h = (x1 + x2) / 2.0 / W, x2 - x1, y2 - y1
        aspect = w / float(max(h, 1))
        ahead = CFG['center'][0] <= cx <= CFG['center'][1] and aspect >= CFG['facing']
        cand = dict(bbox=[x1, y1, x2, y2], conf=round(c, 3), cx=round(cx, 3), aspect=round(aspect, 2), ahead=ahead, h=round(h / float(H), 3))
        key = (ahead, h)
        if best is None or key > best[0]:
            best = (key, cand)
    sign = best[1] if best else None
    if sign and sign['ahead']:
        route, text = 'A', '前方是禁止直行指示牌，左转进入中间道路。'
    else:
        route, text = 'B', ('左侧路口是禁止通行指示牌，直行。' if sign else '前方未发现禁止直行指示牌，直行。')
    report = '前方是禁止直行指示牌' if route == 'A' else ('左侧路口是禁止通行指示牌' if sign else '前方未发现禁止直行指示牌')
    return dict(route=route, text=text, report=report, sign=sign, source=src, n=len(boxes))


def draw(img, res, path):
    v = img.copy()
    s = res['sign']
    if s:
        x1, y1, x2, y2 = s['bbox']
        col = (0, 0, 255) if s['ahead'] else (0, 200, 255)
        cv2.rectangle(v, (x1, y1), (x2, y2), col, 3)
        cv2.putText(v, 'sign %.2f asp %.2f' % (s['conf'], s['aspect']), (x1, max(25, y1 - 10)), 0, 0.9, col, 2)
    cv2.putText(v, 'route %s (%s)' % (res['route'], res['source']), (20, 45), 0, 1.4, (0, 255, 0), 3)
    cv2.imwrite(path, v)


def serve():
    out, sys.stdout = sys.stdout, sys.stderr
    decide(np.zeros((1080, 1440, 3), np.uint8))
    out.write(json.dumps({'ready': True}) + '\n'); out.flush()
    for line in sys.stdin:
        try:
            q = json.loads(line)
            img = cv2.imread(q['image'])
            if img is None:
                res = {'route': None, 'error': 'no image'}
            else:
                res = decide(img)
                if q.get('debug'):
                    draw(img, res, q['debug'])
        except Exception as e:
            res = {'route': None, 'error': str(e)}
        out.write(json.dumps(res, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, 'item') else str(o)) + '\n'); out.flush()


if __name__ == '__main__':
    a = sys.argv[1:]
    if a and a[0] == '--serve':
        serve(); sys.exit(0)
    img = cv2.imread(a[0])
    if img is None:
        print(json.dumps({'route': None, 'error': 'no image'})); sys.exit(1)
    res = decide(img)
    if '--debug' in a:
        draw(img, res, a[a.index('--debug') + 1])
    print(json.dumps(res, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))

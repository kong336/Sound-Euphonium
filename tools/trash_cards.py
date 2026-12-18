#!/usr/bin/env python3
import os, sys, json, time
os.environ.setdefault('YOLO_AUTOINSTALL', 'False'); os.environ.setdefault('YOLO_OFFLINE', 'True')
import numpy as np, cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CATEGORY = {}
for i, (cn, cat) in enumerate([('果核', '厨余垃圾'), ('鱼骨', '厨余垃圾'), ('菜叶', '厨余垃圾'), ('面包', '厨余垃圾'), ('茶渣', '厨余垃圾'),
                               ('剩饭', '厨余垃圾'), ('塑料瓶', '可回收物'), ('报纸/纸张', '可回收物'), ('玻璃瓶', '可回收物'),
                               ('易拉罐', '可回收物'), ('旧衣物', '可回收物'), ('纸箱', '可回收物'), ('烟头', '其他垃圾'),
                               ('用过纸巾', '其他垃圾'), ('破陶瓷', '其他垃圾'), ('贝壳', '其他垃圾'), ('用过的一次性筷子', '其他垃圾'),
                               ('废弃眼镜', '其他垃圾'), ('纽扣电池', '有害垃圾'), ('荧光灯', '有害垃圾'), ('废胶卷', '有害垃圾'),
                               ('油漆', '有害垃圾'), ('药片', '有害垃圾'), ('水银温度计', '有害垃圾')]):
    CATEGORY[i] = (cn, cat)


def crop_card(image, box):
    x1, y1, x2, y2 = box
    h, w = image.shape[:2]
    side = round(max(x2 - x1, y2 - y1) * 1.24)
    l = round((x1 + x2 - side) / 2); t = round((y1 + y2 - side) / 2)
    r, b = l + side, t + side
    return cv2.copyMakeBorder(image[max(0, t):min(h, b), max(0, l):min(w, r)],
                              max(0, -t), max(0, b - h), max(0, -l), max(0, r - w), cv2.BORDER_CONSTANT, value=0)


class CardReader:
    def __init__(self):
        from ultralytics import YOLO
        m = dict(locator='models/trash_locator.onnx', classifier='models/trash_classifier.onnx')
        try:
            m.update(json.load(open(os.path.join(ROOT, 'config/vision.json'), encoding='utf-8')).get('cards', {}))
        except Exception:
            pass
        self.models = m
        self.locator = YOLO(os.path.join(ROOT, m['locator']), task='detect')
        self.classifier = YOLO(os.path.join(ROOT, m['classifier']), task='classify')

    def __call__(self, image, conf=0.25):
        loc = self.locator.predict(image, imgsz=960, conf=conf, iou=.45, max_det=24, verbose=False)[0]
        out = []
        for box, dc in zip(loc.boxes.xyxy.cpu().numpy(), loc.boxes.conf.tolist()):
            r = self.classifier.predict(crop_card(image, box), imgsz=128, verbose=False)[0]
            k = int(r.probs.top1)
            cn, cat = CATEGORY.get(k, (r.names[k], '?'))
            out.append(dict(xyxy=[round(float(v)) for v in box], card=r.names[k], name=cn, category=cat,
                            det_conf=round(float(dc), 3), cls_conf=round(float(r.probs.top1conf), 3)))
        return out


BIN_OF_COLOR = {'green': '厨余垃圾', 'blue': '可回收物', 'grey': '其他垃圾', 'red': '有害垃圾'}


def bin_color(img, box):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    H, W = img.shape[:2]
    patch = img[max(0, int(y1 - 1.6 * h)):max(0, int(y1 - 0.25 * h)), max(0, int(x1 - 0.5 * w)):min(W, int(x2 + 0.5 * w))]
    if patch.size == 0:
        return None
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    hsv = hsv[hsv[:, 2] > 40]
    if len(hsv) < 20:
        return None
    hue, sat = hsv[:, 0].astype(int), hsv[:, 1].astype(int)
    col = sat > 70
    votes = {'green': int(((hue >= 35) & (hue <= 85) & col).sum()), 'blue': int(((hue >= 95) & (hue <= 130) & col).sum()),
             'red': int((((hue <= 10) | (hue >= 165)) & col).sum()), 'grey': int(((sat < 45) & (hsv[:, 2] > 60)).sum())}
    best = max(votes, key=votes.get)
    return best if votes[best] > 0.35 * len(hsv) else None


def judge(img, cards):
    out = []
    for c in cards:
        if c['det_conf'] < 0.5:
            continue
        col = bin_color(img, c['xyxy'])
        if col is None:
            continue
        out.append(dict(c, bin_color=col, bin=BIN_OF_COLOR[col], correct=BIN_OF_COLOR[col] == c['category']))
    return sorted(out, key=lambda c: c['xyxy'][0])


def draw(img, cards, path):
    v = img.copy()
    for c in cards:
        x1, y1, x2, y2 = c['xyxy']
        cv2.rectangle(v, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(v, '%s %.2f' % (c['card'], c['cls_conf']), (x1, max(20, y1 - 6)), 0, 0.6, (0, 0, 255), 2)
    cv2.imwrite(path, v)


if __name__ == '__main__':
    a = sys.argv[1:]
    conf = float(a[a.index('--conf') + 1]) if '--conf' in a else 0.25
    dbg = a[a.index('--debug') + 1] if '--debug' in a else None
    files = [x for x in a if x.lower().endswith(('.jpg', '.png')) and x not in (dbg,)]
    t = time.time(); reader = CardReader(); print('load %.1fs' % (time.time() - t), file=sys.stderr)
    for f in files:
        img = cv2.imread(f)
        t = time.time(); cards = judge(img, reader(img, conf)); dt = time.time() - t
        print(json.dumps(dict(file=os.path.basename(f), seconds=round(dt, 2), cards=[(c['name'], c['category'], c['bin'], '正确' if c['correct'] else '错误', c['cls_conf']) for c in cards]), ensure_ascii=False))
        if dbg:
            os.makedirs(dbg, exist_ok=True); draw(img, cards, os.path.join(dbg, os.path.basename(f)))

#!/usr/bin/env python3
import os, sys, json, time, math, glob, re
os.environ.setdefault('YOLO_AUTOINSTALL', 'False'); os.environ.setdefault('YOLO_OFFLINE', 'True')
import cv2
import numpy as np

OUTP, sys.stdout = sys.stdout, sys.stderr


def emit(d):
    OUTP.write(json.dumps(d, ensure_ascii=False) + '\n'); OUTP.flush()


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
CFG = {
    'people': {'model': 'models/people_v1.onnx', 'imgsz': 640, 'conf': 0.6, 'min_h': 0.05, 'log_low': 0.4,
               'max_dist': 1.4, 'row_depth': 0.25, 'behind_gap': 0.12, 'names': {'0': 'resident', '1': 'non_resident'}},
    'street_bike': {'model': 'models/street_bike.onnx', 'imgsz': 832, 'conf': 0.4, 'min_h': 0.12,
                    'burst_conf': 0.25, 'burst_need': 2, 'cut_span_margin': 0.0},
    'parking': {'model': 'workspace/src/OrbbecSDK_ROS/script/shijue/exported_models/bike_fall_down.onnx', 'imgsz': 640,
                'conf': 0.37, 'min_h': 0.03, 'merge_m': 0.065,
                'zoom': {'y': [0.36, 0.72], 'tile_w': 0.5, 'tiles': 3, 'conf': 0.45}, 'burst_m': 0.03, 'stand_cm': 16.0, 'lie_cm': 15.0},
    'bins': {'model': 'models/bin_lid.onnx', 'imgsz': 640, 'conf': 0.4, 'min_h': 0.05, 'log_low': 0.05, 'weak_conf': 0.05,
             'kind': {'model': 'models/bin_kind_960.onnx', 'imgsz': 960, 'lid': 'models/lid.npy'}},
    'words': {'bike': '非机动车'},
    'lots': {'1': [0.53, 3.395], '2': [0.53, 2.7], '3': [0.55, 2.0]},
    'streets': {'A': {'2': 'A', '4': 'A', '7': 'A', '8': 'B', '10': 'B', '17': 'B'},
                'B': {'2': 'A', '4': 'A', '12': 'A', '13': 'B', '15': 'B', '6': 'B'}},
    'out_dir': 'logs/vision',
}
try:
    user = json.load(open(os.path.join(ROOT, 'config/vision.json'), encoding='utf-8'))
    for k in ('people', 'street_bike', 'streets', 'bins', 'words', 'parking', 'lots'):
        if k in user:
            CFG[k] = dict(CFG[k], **user[k]) if k != 'streets' else user[k]
except Exception:
    pass
OUT = os.path.join(ROOT, CFG['out_dir'], time.strftime('%Y%m%d_%H%M%S'))
os.makedirs(OUT, exist_ok=True)


def upload(task, result, img=None, sub_id='', extra=''):
    if os.environ.get('RC_NO_REFEREE'):
        return
    try:
        import referee
        referee.report(task, result, img, sub_id=sub_id, extra=extra)
    except Exception as e:
        print('referee upload failed: %s' % e, file=sys.stderr)

_models = {}


def model(key):
    if key not in _models:
        from ultralytics import YOLO
        _models[key] = YOLO(os.path.join(ROOT, CFG[key]['model']), task='detect')
    return _models[key]


_lid = {}


def bin_lid_closed(img, box, lidfile):
    import numpy as np
    if lidfile not in _lid:
        _lid[lidfile] = np.load(os.path.join(ROOT, lidfile))
    w = _lid[lidfile]
    x1, y1, x2, y2 = [int(v) for v in box]
    crop = img[max(0, y1):y2, max(0, x1):x2]
    if crop.size == 0:
        return 1
    upper = crop[:max(1, round(crop.shape[0] * 0.52))]
    patch = cv2.resize(upper, (48, 32), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).astype(np.float32) / 255
    v = hsv[:, :, 2]; v = (v - v.mean()) / max(v.std(), 0.04)
    g = cv2.Sobel(v, cv2.CV_32F, 0, 1, ksize=3) / 4
    f = np.concatenate([cv2.resize(ch, (12, 12), interpolation=cv2.INTER_AREA).ravel() for ch in (v, hsv[:, :, 1], g)])
    return int(f @ w[:-1] + w[-1] >= 0)


def detect(key, img):
    c = CFG[key]
    if key == 'bins' and c.get('kind'):
        k = c['kind']
        if 'bins_kind' not in CFG:
            CFG['bins_kind'] = dict(c, model=k['model'], imgsz=k.get('imgsz', 960))
        keep, low = detect('bins_kind', img)
        for b in keep + low:
            b['cls'] = 2 * b['cls'] + bin_lid_closed(img, b['box'], k['lid'])
        return keep, low
    H = img.shape[0]
    r = model(key).predict(img, imgsz=c['imgsz'], conf=min(c['conf'], c.get('log_low', c['conf'])), iou=0.5,
                           agnostic_nms=True, verbose=False)[0]
    keep, low = [], []
    for b in r.boxes:
        x1, y1, x2, y2 = [float(v) for v in b.xyxy[0]]
        d = dict(box=[round(x1), round(y1), round(x2), round(y2)], conf=round(float(b.conf[0]), 3), cls=int(b.cls[0]),
                 h=round((y2 - y1) / H, 3))
        if d['conf'] >= c['conf'] and d['h'] >= c['min_h']:
            keep.append(d)
        else:
            low.append(d)
    return keep, low


EXT = json.load(open(os.path.join(ROOT, 'config/camera_extrinsics.json')))


def ground_dist(v, H):
    import math
    K = EXT['intrinsics_color']['K']
    fy, cy = K[1][1] * H / 480.0, K[1][2] * H / 480.0
    ang = math.radians(EXT['pitch_down_deg']) + math.atan((v - cy) / fy)
    return EXT['camera_height_m'] / math.tan(ang) if ang > 0.01 else 99.0


def floor_point(u, v, W, H):
    import math
    K = EXT['intrinsics_color']['K']
    fx, cx = K[0][0] * W / 640.0, K[0][2] * W / 640.0
    fy, cy = K[1][1] * H / 480.0, K[1][2] * H / 480.0
    th = math.radians(EXT['pitch_down_deg']); h = EXT['camera_height_m']
    xn, yn = (u - cx) / fx, (v - cy) / fy
    down = yn * math.cos(th) + math.sin(th)
    if down <= 0.005:
        return 99.0, 0.0
    t = h / down
    return t * (math.cos(th) - yn * math.sin(th)), -t * xn


def to_map(pose, fwd, left):
    import math
    if not pose:
        return None
    x, y, yaw = pose
    f = fwd + CFG['street_bike'].get('cam_x', 0.05)
    return [round(x + f * math.cos(yaw) - left * math.sin(yaw), 3), round(y + f * math.sin(yaw) + left * math.cos(yaw), 3)]


def front_bike(people, bikes, W, H, pose):
    sb = CFG['street_bike']
    for o in people + bikes:
        x1, y1, x2, y2 = o['box']
        f, l = floor_point((x1 + x2) / 2.0, y2, W, H)
        o['fwd'], o['left'] = round(f, 3), round(l, 3)
        o['map'] = to_map(pose, f, l)
        o['view_yaw'] = round(pose[2], 3) if pose else None
        if x1 <= 0.01 * W or x2 >= 0.99 * W:
            o['cut'] = True
    if people:
        row = min(p['fwd'] for p in people)
        lo, hi = min(p['left'] for p in people), max(p['left'] for p in people)
    else:
        row, lo, hi = sb.get('row_default', 1.0), -9, 9
    m = sb.get('span_margin', 0.10)
    for b in bikes:
        b['in_front'] = b['fwd'] <= row + sb.get('row_margin', -0.02)
        x1, _, x2, y2 = b['box']
        _, la = floor_point(x1, y2, W, H); _, lb = floor_point(x2, y2, W, H)
        mm = sb.get('cut_span_margin', 0.0) if b.get('cut') else m
        b['in_row'] = max(la, lb) >= lo - mm and min(la, lb) <= hi + mm
    ok = [b for b in bikes if b['in_front'] and b['in_row']]
    return (min(ok, key=lambda b: b['fwd']) if ok else None), round(row, 3)


_poses = {}


def pose_of(path):
    d = os.path.dirname(path)
    if os.path.basename(path) not in _poses.get(d, {}):
        _poses[d] = {}
        try:
            with open(os.path.join(d, 'index.jsonl'), encoding='utf-8', errors='replace') as f:
                for l in f:
                    try:
                        r = json.loads(l); _poses[d][r['file']] = r.get('pose')
                    except Exception:
                        continue
        except OSError:
            pass
    return _poses[d].get(os.path.basename(path))


def street_of(line, goal):
    return CFG['streets'].get(line, {}).get(str(goal))


results = []


def people_distance(people, img_path, W, H):
    from people_depth import person_dist
    dp = os.path.splitext(img_path)[0] + '_depth.png'
    dep = cv2.imread(dp, -1) if os.path.exists(dp) else None
    for p in people:
        x1, y1, x2, y2 = p['box']
        f, _ = floor_point((x1 + x2) / 2.0, y2, W, H)
        p['floor_dist'] = round(f, 3)
        overlap = any(q is not p and min(x2, q['box'][2]) - max(x1, q['box'][0]) > .2 * (x2 - x1)
                      and min(y2, q['box'][3]) - max(y1, q['box'][1]) > 0 for q in people)
        d = person_dist(dep, p['box'], W, H) if dep is not None and not overlap else None
        p['depth_dist'] = d
        p['dist'], p['dist_src'] = (d, 'depth') if d is not None else (round(f, 3), 'floor')


_IDG = []
NON_RESIDENT_IDS = ('masked_thief', 'armscrossed_man')


def _id_feat(img):
    h = img.shape[0]; up = img[:max(2, int(h * .55))]
    up = cv2.resize(up, (32, 40), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(up, cv2.COLOR_BGR2HSV)
    f = []
    for part in (hsv[:14], hsv[14:]):
        hist = cv2.calcHist([part], [0, 1], None, [18, 4], [0, 180, 0, 256]).flatten()
        f.append(hist / (hist.sum() + 1e-6))
    lab = cv2.cvtColor(cv2.resize(up, (8, 10)), cv2.COLOR_BGR2LAB).astype('float32').flatten() / 255.
    return np.concatenate(f), lab


_IDC = {}


def identify_cls(crop):
    if 'sess' not in _IDC:
        p = os.path.join(ROOT, CFG['people'].get('identity_model', 'models/people_id_cls.onnx'))
        if not os.path.exists(p):
            _IDC['sess'] = None
        else:
            import onnxruntime as ort
            o = ort.SessionOptions(); o.intra_op_num_threads = 2
            _IDC['sess'] = ort.InferenceSession(p, o, providers=['CPUExecutionProvider'])
            _IDC['names'] = json.load(open(os.path.join(os.path.dirname(p), 'people_id_cls.names.json')))
    s = _IDC['sess']
    if s is None or crop.size == 0:
        return None
    x = cv2.resize(crop, (128, 256), interpolation=cv2.INTER_LINEAR)[:, :, ::-1].astype('float32') / 255.
    x = (x - np.array([.485, .456, .406], 'float32')) / np.array([.229, .224, .225], 'float32')
    pr = s.run(None, {'images': np.ascontiguousarray(x.transpose(2, 0, 1)[None])})[0][0]
    i = int(pr.argmax())
    return _IDC['names'][i], float(pr[i])


def identify(crop):
    if not _IDG:
        root = os.path.join(ROOT, CFG['people'].get('identity_gallery', 'models/people_id'))
        for name in sorted(os.listdir(root)):
            dd = os.path.join(root, name)
            if os.path.isdir(dd):
                for fn in os.listdir(dd):
                    im = cv2.imread(os.path.join(dd, fn))
                    if im is not None:
                        _IDG.append((name, _id_feat(im)))
    a = _id_feat(crop); best = {}
    for name, b in _IDG:
        d = 0.5 * np.sum((a[0] - b[0]) ** 2 / (a[0] + b[0] + 1e-9)) + 2.0 * np.sqrt(np.mean((a[1] - b[1]) ** 2))
        best[name] = min(best.get(name, 9.), d)
    s = sorted(best.items(), key=lambda kv: kv[1])
    return s[0][0], float(s[0][1]), float(s[1][1] / max(1e-6, s[0][1]))


def occluded_feet(people, bikes, W, H):
    K = EXT['intrinsics_color']['K']; fy, cy = K[1][1] * H / 480.0, K[1][2] * H / 480.0
    th = math.radians(EXT['pitch_down_deg']); hc = EXT['camera_height_m']
    ang = lambda v: th + math.atan((v - cy) / fy)
    def hidden(p):
        x1, y1, x2, y2 = p['box']; ph = y2 - y1
        return any(min(x2, q['box'][2]) - max(x1, q['box'][0]) > .5 * (x2 - x1) and q['box'][1] < y2 - .05 * ph and q['box'][3] > y2
                   for q in bikes)
    occ = [p for p in people if hidden(p)]
    ref = [hc - p['dist'] * math.tan(ang(p['box'][1])) for p in people if p not in occ and p['dist'] < 3]
    if not occ or not ref:
        return
    hf = sorted(ref)[len(ref) // 2]
    for p in occ:
        a = ang(p['box'][1])
        if hc - hf > 0.02 and a > 0.005:
            d = (hc - hf) / math.tan(a)
            if d < p['dist']:
                p['dist_feet'], p['dist'], p['dist_src'], p['feet_hidden'] = p['dist'], round(d, 3), 'top', True


def _iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    return i / max(1, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def street_bikes_burst(path, img):
    sb = CFG['street_bike']
    sibs = [p for p in burst_siblings(path)]
    if not sibs:
        return detect('street_bike', img)
    old = sb['conf']; sb['conf'] = sb.get('burst_conf', 0.25)
    try:
        first, low = detect('street_bike', img)
        frames = [first]
        for p in sibs:
            im = cv2.imread(p)
            if im is not None and im.shape == img.shape:
                frames.append(detect('street_bike', im)[0])
    finally:
        sb['conf'] = old
    need = min(sb.get('burst_need', 2), len(frames))
    out = []
    for b in first:
        hits = [max((x for x in f if _iou(b['box'], x['box']) >= 0.5), key=lambda x: x['conf'], default=None) for f in frames[1:]]
        hits = [h for h in hits if h]
        if 1 + len(hits) >= need:
            b = dict(b); b['conf'] = round((b['conf'] + sum(h['conf'] for h in hits)) / (1 + len(hits)), 3)
            b['frames'] = 1 + len(hits); out.append(b)
    return out, low


def job_people(j, img):
    people, plow = detect('people', img)
    people_distance(people, j['image'], img.shape[1], img.shape[0])
    bikes, blow = street_bikes_burst(j['image'], img)
    occluded_feet(people, bikes, img.shape[1], img.shape[0])
    far = [p for p in people if p['dist'] > CFG['people']['max_dist']]
    people = [p for p in people if p['dist'] <= CFG['people']['max_dist']]
    for p in far:
        p['why'] = 'far'
    W, H = img.shape[1], img.shape[0]
    for p in people:
        x1, y1, x2, y2 = p['box']
        p['lat'] = round(floor_point((x1 + x2) / 2.0, y2, W, H)[1], 3)
    backs = []
    if people:
        cut = min(p['dist'] for p in people) + CFG['people'].get('row_depth', 0.25)
        for p in people:
            if p['dist'] > cut:
                p['why'] = 'far'
                far.append(p)
        people = [p for p in people if p['dist'] <= cut]
    bg = CFG['people'].get('behind_gap', 0.12)
    behind = []
    for p in people:
        lft = [q for q in people if q['lat'] < p['lat'] - .03 and q['dist'] < p['dist']]
        rgt = [q for q in people if q['lat'] > p['lat'] + .03 and q['dist'] < p['dist']]
        if lft and rgt:
            a, b = max(lft, key=lambda q: q['lat']), min(rgt, key=lambda q: q['lat'])
            line = a['dist'] + (b['dist'] - a['dist']) * (p['lat'] - a['lat']) / (b['lat'] - a['lat'])
            if p['dist'] - line > bg + (0.08 if p.get('feet_hidden') else 0.0):
                p['why'] = 'behind'
                behind.append(p)
    people = [p for p in people if p not in behind]
    far += behind
    plow = far + plow
    names = CFG['people']['names']
    for p in people:
        p['kind'] = names.get(str(p['cls']), str(p['cls']))
    if CFG['people'].get('identity', True):
        for p in people:
            x1, y1, x2, y2 = p['box']
            crop = img[max(0, y1):y2, max(0, x1):x2]
            try:
                c = identify_cls(crop)
            except Exception as e:
                c = None; p['identity_cls_error'] = str(e)
            if c and c[0] != 'unknown' and c[1] >= CFG['people'].get('id_cls_min', 0.5):
                p['identity'], p['id_prob'], p['id_src'] = c[0], round(c[1], 3), 'cls'
                k = 'non_resident' if c[0] in NON_RESIDENT_IDS else 'resident'
                if k != p['kind']:
                    p['kind_model'], p['kind'], p['id_override'] = p['kind'], k, True
                continue
            if c:
                p['id_cls'] = [c[0], round(c[1], 3)]
            try:
                idn, d, m = identify(crop)
            except Exception as e:
                p['identity_error'] = str(e); continue
            p['identity'], p['id_d'], p['id_margin'], p['id_src'] = idn, round(d, 3), round(m, 2), 'knn'
            if d <= CFG['people'].get('id_max_d', 0.40) and m >= CFG['people'].get('id_margin', 1.2):
                k = 'non_resident' if idn in NON_RESIDENT_IDS else 'resident'
                if k != p['kind']:
                    p['kind_model'], p['kind'], p['id_override'] = p['kind'], k, True
    v = img.copy()
    for p in people:
        col = (0, 0, 255) if p['kind'] == 'non_resident' else (0, 200, 0)
        x1, y1, x2, y2 = p['box']
        cv2.rectangle(v, (x1, y1), (x2, y2), col, 3)
        cv2.putText(v, '%s %.2f %.2fm' % ('NON' if p['kind'] == 'non_resident' else 'RES', p['conf'], p['dist']),
                    (x1, max(25, y1 - 8)), 0, 0.8, col, 2)
    for p in far:
        x1, y1, x2, y2 = p['box']
        cv2.rectangle(v, (x1, y1), (x2, y2), (160, 160, 160), 2)
        cv2.putText(v, '%s %.1fm' % (p.get('why', 'far'), p['dist']), (x1, max(25, y1 - 8)), 0, 0.6, (160, 160, 160), 2)
    for b in backs:
        x1, y1, x2, y2 = b['box']
        cv2.rectangle(v, (x1, y1), (x2, y2), (255, 0, 255), 2)
        cv2.putText(v, 'back %.1fm' % b['dist'], (x1, max(25, y1 - 8)), 0, 0.6, (255, 0, 255), 2)
    for b in bikes:
        x1, y1, x2, y2 = b['box']
        cv2.rectangle(v, (x1, y1), (x2, y2), (255, 160, 0), 3)
        cv2.putText(v, 'bike %.2f' % b['conf'], (x1, max(25, y1 - 8)), 0, 0.8, (255, 160, 0), 2)
    fb, row = front_bike(people, bikes, img.shape[1], img.shape[0], j.get('pose') or pose_of(j['image']))
    if fb:
        x1, y1, x2, y2 = fb['box']
        cv2.rectangle(v, (x1, y1), (x2, y2), (0, 0, 255), 6)
        cv2.putText(v, 'ILLEGAL %.2fm' % fb['fwd'], (x1, min(img.shape[0] - 10, y2 + 30)), 0, 1.0, (0, 0, 255), 3)
    street = street_of(j.get('line'), j.get('goal'))
    out = os.path.join(OUT, 'g%02d_people%s.jpg' % (j.get('goal', 0), '_v%d' % int(j['view']) if int(j.get('view', 0)) else ''))
    cv2.imwrite(out, v)
    res = dict(street=street, residents=sum(p['kind'] == 'resident' for p in people),
                non_residents=sum(p['kind'] == 'non_resident' for p in people), bikes=1 if fb else 0,
                bikes_seen=len(bikes), row_dist=row, front_bike=fb, backs=[b['box'] for b in backs],
                people=people, bike_boxes=bikes, low=dict(people=plow, bikes=blow), result_image=out)
    if int(j.get('view', 0)) > 0:
        def score(x):
            fb_ = x.get('front_bike') or {}
            return (x['residents'] + x['non_residents'], x.get('bikes', 0), fb_.get('conf', 0))
        prev = [x for x in results if x.get('task') == 1 and x.get('goal') == j.get('goal') and not x.get('superseded') and 'residents' in x]
        for x in prev:
            if score(res) > score(x):
                x['superseded'] = True
            else:
                res['superseded'] = True
        res['view'] = int(j.get('view', 0))
    return res


def burst_siblings(path):
    base = os.path.basename(path); m = re.match(r'(\d{9})_(V\d+_t\d+)_', base)
    if not m: return []
    t = int(m.group(1)); out = []
    for p in glob.glob(os.path.join(os.path.dirname(path), '*_%s_*.jpg' % m.group(2))):
        b = os.path.basename(p)
        if p != path and b[:9].isdigit() and abs(int(b[:9]) - t) <= 600 and not b.endswith('_depth.jpg'):
            out.append(p)
    return sorted(out)


def park_zoom(img, whole):
    z = CFG['parking'].get('zoom')
    if not z:
        return []
    H, W = img.shape[:2]
    y0, y1 = int(z['y'][0] * H), int(z['y'][1] * H)
    tw = int(W * z.get('tile_w', 0.5)); n = z.get('tiles', 3)
    xs = [int(k * (W - tw) / max(1, n - 1)) for k in range(n)]
    old = CFG['parking']['conf']; CFG['parking']['conf'] = z.get('conf', old)
    found = []
    try:
        for x0 in xs:
            bs, _ = detect('parking', img[y0:y1, x0:x0 + tw])
            for b in bs:
                bx1, by1, bx2, by2 = b['box']
                if (bx1 <= 2 and x0 > 0) or (bx2 >= tw - 2 and x0 + tw < W) or by1 <= 2 or by2 >= (y1 - y0) - 2:
                    continue
                b = dict(b, box=[bx1 + x0, by1 + y0, bx2 + x0, by2 + y0], zoom=True)
                found.append(b)
    finally:
        CFG['parking']['conf'] = old
    out = []
    for b in sorted(found, key=lambda b: -b['conf']):
        if any(_iou(b['box'], w['box']) > 0.3 for w in whole) or any(_iou(b['box'], o['box']) > 0.3 for o in out):
            continue
        out.append(b)
    return out


def park_boxes(img, pose):
    H, W = img.shape[:2]
    bikes, _ = detect('parking', img)
    bikes += park_zoom(img, bikes)
    fy = EXT['intrinsics_color']['K'][1][1] * H / 480.0; ch = EXT['camera_height_m']
    for b in bikes:
        x1, y1, x2, y2 = b['box']
        b['state'] = b['state_model'] = 'fallen' if b['cls'] == CFG['parking'].get('fallen_cls', 0) else 'normal'
        f, l = floor_point((x1 + x2) / 2.0, y2, W, H)
        b['fwd'], b['left'], b['map'] = round(f, 3), round(l, 3), to_map(pose, f, l)
        b['edge'] = x1 <= 0.01 * W or x2 >= 0.99 * W
        cut = b['edge'] or y2 >= H - 4 or y1 <= 4
        b['h_cm'] = round((y2 - y1) / fy * math.hypot(f, ch) * 100, 1)
        if not cut:
            if b['state'] == 'fallen' and b['h_cm'] >= CFG['parking'].get('stand_cm', 16.0):
                b['state'] = 'normal'; b['state_src'] = 'height'
            elif b['state'] == 'normal' and b['h_cm'] <= CFG['parking'].get('lie_cm', 15.0):
                b['state'] = 'fallen'; b['state_src'] = 'height'
    return [b for b in bikes if b.get('map')]


def burst_vote(frames):
    frames = [f for f in frames if f is not None]
    if not frames: return []
    need = 2 if len(frames) >= 3 else 1
    pts = [dict(b, _f=n) for n, bs in enumerate(frames) for b in bs]
    tol = CFG['parking'].get('burst_m', 0.03); clusters = []
    for b in sorted(pts, key=lambda b: -b['conf']):
        for c in clusters:
            if not any(x['_f'] == b['_f'] for x in c) and min(math.hypot(b['map'][0] - x['map'][0], b['map'][1] - x['map'][1]) for x in c) < tol:
                c.append(b); break
        else:
            clusters.append([b])
    out = []
    for c in clusters:
        seen = {x['_f'] for x in c}
        if len(seen) < need: continue
        score = {'normal': 0.0, 'fallen': 0.0}
        for x in c: score[x['state']] += x['conf']
        r = dict(next(x for x in c if x['_f'] == min(seen)) if any(x['_f'] == 0 for x in c) else c[0])
        r['state'] = 'normal' if score['normal'] >= score['fallen'] else 'fallen'
        r['map'] = [round(sum(x['map'][0] for x in c) / len(c), 3), round(sum(x['map'][1] for x in c) / len(c), 3)]
        r['edge'] = all(x['edge'] for x in c); r['frames'] = len(seen); r.pop('_f', None)
        out.append(r)
    return out


def job_parking(j, img):
    H, W = img.shape[:2]
    pose = j.get('pose') or pose_of(j['image'])
    frames = [(j['image'], img)] + [(p, cv2.imread(p)) for p in burst_siblings(j['image'])]
    bikes = burst_vote([park_boxes(im, pose) for _, im in frames if im is not None and im.shape[:2] == (H, W)])
    v = img.copy()
    for b in bikes:
        x1, y1, x2, y2 = b['box']
        col = (0, 0, 255) if b['state'] == 'fallen' else (0, 200, 0)
        cv2.rectangle(v, (x1, y1), (x2, y2), col, 3)
        cv2.putText(v, '%s %.2f' % ('FALLEN' if b['state'] == 'fallen' else 'normal', b['conf']), (x1, max(25, y1 - 8)), 0, 0.8, col, 2)
    out = os.path.join(OUT, 'g%02d_parking_%d.jpg' % (j.get('goal', 0), j.get('id', 0)))
    cv2.imwrite(out, v)
    res = dict(park_bikes=bikes, pose=pose, result_image=out, view=int(j.get('view', 0)))
    views = int(j.get('views', 1))
    if views >= 3 and int(j.get('view', 0)) == views - 1 and CFG['parking'].get('stitch', True):
        imgs = [x['image'] for x in results if x.get('task') == 3 and x.get('goal') == j.get('goal') and x.get('image')]
        res['park_stitch'] = park_stitch((imgs + [j['image']])[-views:], j.get('goal', 0))
    return res


def park_stitch(imgs, goal):
    import subprocess
    raw = os.path.join(OUT, 'g%02d_parking_pano_raw.jpg' % goal)
    try:
        p = subprocess.run(['/usr/bin/python3', os.path.join(ROOT, 'tools/bike_stitch_offline.py'), '--output', raw] + list(imgs),
                           capture_output=True, text=True, timeout=40)
        r = json.loads(p.stdout.strip().split('\n')[-1])
    except Exception as e:
        return dict(ok=False, error=str(e)[:200])
    if not r.get('ok'):
        return dict(ok=False, error=str(r.get('error'))[:200])
    pano = cv2.imread(raw)
    if pano is None:
        return dict(ok=False, error='panorama not readable')
    H, W = pano.shape[:2]
    if W < CFG['parking'].get('pano_min_aspect', 2.8) * H:
        return dict(ok=False, error='panorama %dx%d: not all photos stitched' % (W, H))
    s = H; step = max(1, int(s * 0.6))
    xs = list(range(0, max(1, W - s) + 1, step))
    if xs[-1] + s < W:
        xs.append(W - s)
    boxes = []
    for x0 in xs:
        bs, _ = detect('parking', pano[:, x0:x0 + s])
        for b in bs:
            x1, y1, x2, y2 = b['box']
            b['cut'] = (x1 < 3 and x0 > 0) or (x2 > s - 3 and x0 + s < W)
            b['box'] = [x1 + x0, y1, x2 + x0, y2]
            boxes.append(b)
    keep = []
    for b in sorted(boxes, key=lambda b: (b['cut'], -b['conf'])):
        x1, y1, x2, y2 = b['box']; a = (x2 - x1) * (y2 - y1)
        dup = False
        for k in keep:
            X1, Y1, X2, Y2 = k['box']
            inter = max(0, min(x2, X2) - max(x1, X1)) * max(0, min(y2, Y2) - max(y1, Y1)); ka = (X2 - X1) * (Y2 - Y1)
            if inter / max(1, min(a, ka)) > 0.6 or inter / max(1, a + ka - inter) > 0.45:
                dup = True; break
        if not dup:
            keep.append(b)
    v = pano.copy()
    for b in keep:
        b['state'] = 'fallen' if b['cls'] == CFG['parking'].get('fallen_cls', 0) else 'normal'
        x1, y1, x2, y2 = b['box']; col = (0, 0, 255) if b['state'] == 'fallen' else (0, 200, 0)
        cv2.rectangle(v, (x1, y1), (x2, y2), col, 3)
        cv2.putText(v, '%s %.2f' % ('FALLEN' if b['state'] == 'fallen' else 'normal', b['conf']), (x1, max(25, y1 - 8)), 0, 0.8, col, 2)
    st = [b['state'] for b in keep]
    single = max([len(x.get('park_bikes', [])) for x in results if x.get('task') == 3 and x.get('image') in imgs] + [0])
    if len(keep) < single:
        return dict(ok=False, error='panorama %d bikes < single view %d' % (len(keep), single), image=raw)
    cv2.putText(v, 'normal %d  fallen %d' % (st.count('normal'), st.count('fallen')), (20, 40), 0, 1.2, (0, 255, 255), 3)
    out = os.path.join(OUT, 'g%02d_parking_pano.jpg' % goal)
    cv2.imwrite(out, v)
    return dict(ok=True, standing=st.count('normal'), fallen=st.count('fallen'), image=out, tiles=len(xs),
                shape=[W, H], method=r.get('method'), bikes=[dict(box=b['box'], state=b['state'], conf=b['conf']) for b in keep])


def parking_merge(results):
    pts = []
    for n, r in enumerate(results):
        if r.get('task') == 3:
            for b in r.get('park_bikes', []):
                if b.get('map'):
                    b['_view'] = n; pts.append(b)
    if not pts:
        return None
    zx, zy = CFG['parking'].get('zone_x', (-0.4, 0.3)), CFG['parking'].get('zone_y', (-0.2, 2.3))
    pts = [b for b in pts if zx[0] <= b['map'][0] <= zx[1] and zy[0] <= b['map'][1] <= zy[1]]
    if not pts:
        return None
    whole = [b for b in pts if not b['edge']]
    pts = [b for b in pts if not b['edge'] or not any(
        math.hypot(b['map'][0] - w['map'][0], b['map'][1] - w['map'][1]) < CFG['parking'].get('edge_drop_m', 0.25) for w in whole)]
    merge = CFG['parking'].get('merge_m', 0.065)
    clusters = []
    for b in sorted(pts, key=lambda b: -b['conf']):
        best = None
        for c in clusters:
            if any(x['_view'] == b['_view'] for x in c):
                continue
            dd = min(math.hypot(x['map'][0] - b['map'][0], x['map'][1] - b['map'][1]) for x in c)
            if dd < merge and (best is None or dd < best[0]):
                best = (dd, c)
        if best: best[1].append(b)
        else: clusters.append([b])
    states = []
    for c in clusters:
        score = {'normal': 0.0, 'fallen': 0.0}
        for x in c: score[x['state']] += x['conf'] * (0.5 if x['edge'] else 1.0)
        states.append('normal' if score['normal'] >= score['fallen'] else 'fallen')
    return dict(standing=states.count('normal'), fallen=states.count('fallen'),
                bikes=[dict(map=c[0]['map'], state=s, views=len(c)) for c, s in zip(clusters, states)])


def job_temperature(j, img):
    import ir_floor
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    masks = ir_floor.overlay_mask(img)
    box = ir_floor.building(gray)
    spots, ref = ir_floor.hot_spots(gray, masks, box)
    per = {}
    for s in spots:
        f = ir_floor.floor_of(s['cy'], box, H)[0]
        x0, y0, x1, y1 = per.get(f, (9999, 9999, -1, -1))
        per[f] = (min(x0, s['x']), min(y0, s['y']), max(x1, s['x'] + s['w']), max(y1, s['y'] + s['h']))
    fallback = False
    clean = cv2.inpaint(img, masks[0].astype(np.uint8), 3, cv2.INPAINT_TELEA)
    if not per:
        g = cv2.GaussianBlur(cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY), (7, 7), 0)
        roi = g[box['T']:box['B'], box['L']:box['R']]
        _, _, _, (mx, my) = cv2.minMaxLoc(roi)
        cx, cy = mx + box['L'], my + box['T']
        per[ir_floor.floor_of(cy, box, H)[0]] = (cx - 6, cy - 6, cx + 6, cy + 6)
        fallback = True
    floors = sorted(per)
    S = 3
    v = cv2.resize(clean, (W * S, H * S), interpolation=cv2.INTER_CUBIC)
    cuts = box.get('cuts') or []
    for y in cuts[1:-1]:
        cv2.line(v, (box['L'] * S, int(y * S)), (box['R'] * S, int(y * S)), (255, 255, 255), 1)
    n = ir_floor.CFG['floors']
    for k in range(n):
        if k + 1 < len(cuts):
            y = int((cuts[k] + min(cuts[k + 1], H)) / 2 * S)
            if y < H * S:
                cv2.putText(v, '%dF' % (n - k), (box['L'] * S + 6, y), 0, 0.9, (255, 255, 255), 2)
    for f, (x0, y0, x1, y1) in per.items():
        p = 4
        cv2.rectangle(v, ((x0 - p) * S, (y0 - p) * S), ((x1 + p) * S, (y1 + p) * S), (0, 255, 0), 3)
        cv2.putText(v, '%dF HOT' % f, ((x1 + p) * S + 8, (y0 + y1) * S // 2 + 10), 0, 1.0, (0, 255, 0), 3)
    rgb = cv2.imread(j['image'].rsplit('.', 1)[0] + '_rgb.jpg')
    if rgb is not None:
        rgb = cv2.resize(rgb, (int(rgb.shape[1] * v.shape[0] / rgb.shape[0]), v.shape[0]))
        v = np.hstack([v, rgb])
    out = os.path.join(OUT, 'g%02d_thermal.jpg' % j.get('goal', 0))
    cv2.imwrite(out, v)
    where = '、'.join('%d楼' % f for f in floors)
    line = 'D座大厦在%s处发现高温情况' % where
    upload('temperature', 'D座大厦在%s处发现高温情况' % where, out, sub_id='D座大厦',
           extra='fallback' if fallback else 'spots=%d' % len(spots))
    return dict(floors=floors, fallback=fallback, lines=[line], result_image=out, ref=round(float(ref), 1),
                spots=[dict(cx=round(s['cx']), cy=round(s['cy']), area=s['area'], peak=s['peak']) for s in spots])


def job_fire(j, img):
    import fire_plate
    r = fire_plate.fire(img)
    view, views = int(j.get('view', 0)), int(j.get('views', 1))
    out = os.path.join(OUT, 'g%02d_fire%s.jpg' % (j.get('goal', 0), '_v%d' % view if view else ''))
    fire_plate.draw(img, 'fire', r, out)
    r = dict(r, lines=[r['sentence']], result_image=out, view=view)
    if views > 1:
        same = [x for x in results if x.get('task') == j.get('task') and x.get('goal') == j.get('goal') and 'count' in x]
        def score(x):
            return (x['count'], sum(f.get('conf', 0) for f in x.get('fires', [])), x.get('view', 0))
        best = max(same + [r], key=score)
        name = best['name'] or next((x['name'] for x in same + [r] if x.get('name')), None)
        if name and not best['name']:
            best['name'] = name
            best['sentence'] = '%s发现火灾隐患%d个' % (name if name.endswith('大厦') else name + '大厦', best['count'])
        for x in same + [r]:
            x['lines'] = [best['sentence']] if x is best else []
            x['best_view'] = x is best
        if view < views - 1:
            return r
        r['views_compared'] = [(x.get('view', 0), x['count']) for x in same + [r]]
        upload('fire', best['sentence'], best['result_image'], sub_id=best['name'] or '楼宇',
               extra='OCR:%s view%d/%d' % ('/'.join(best['ocr'][:3]), best.get('view', 0), views))
        return r
    upload('fire', r['sentence'], out, sub_id=r['name'] or '楼宇', extra='OCR:%s' % '/'.join(r['ocr'][:3]))
    return r


def lot_of(pose):
    lots = CFG.get('lots') or {}
    if not pose or not lots:
        return None
    return int(min(lots, key=lambda k: math.hypot(lots[k][0] - pose[0], lots[k][1] - pose[1])))


def job_plate(j, img):
    import fire_plate
    pose = j.get('pose') or pose_of(j['image'])
    _plates['n'] += 1
    lot = lot_of(pose) or _plates['n']
    r = fire_plate.plate(img, lot)
    out = os.path.join(OUT, 'g%02d_plate.jpg' % j.get('goal', 0))
    fire_plate.draw(img, 'plate', r, out)
    upload('plate', r['sentence'], out, sub_id='%d号停车位' % lot,
           extra='OCR:%s' % '/'.join(r['ocr'][:3]))
    return dict(r, lot=lot, lines=[r['sentence']], result_image=out)


_plates = {'n': 0}


def job_meter(j, img):
    import meter_station, glob, statistics
    r = meter_station.read(img)
    import meter_locate
    def agrees(im, m):
        loc = meter_locate.locate(im)
        if not (loc and m):
            return False
        x, y, rr = m['dial']
        return math.hypot(x - loc['cx'], y - loc['cy']) < 0.35 * loc['r'] and 0.6 < rr / loc['r'] < 1.6
    def masked(im):
        import numpy as np
        loc = meter_locate.locate(im)
        if not loc:
            return None
        h, w = im.shape[:2]; s = 1.6 * loc['r']
        x0, y0 = max(0, int(loc['cx'] - s)), max(0, int(loc['cy'] - s))
        x1, y1 = min(w, int(loc['cx'] + s)), min(h, int(loc['cy'] + s))
        out = np.empty_like(im); out[:] = np.median(im.reshape(-1, 3), axis=0).astype(im.dtype)
        out[y0:y1, x0:x1] = im[y0:y1, x0:x1]
        d = meter_station.read_dial(out)
        return d if d and agrees(im, d['m']) else None
    reads = [(r['dial']['temp'], r['dial']['humidity'], img, r['_m'])] if r.get('_m') and agrees(img, r['_m']) else []
    rejected = 1 if r.get('_m') and not reads else 0
    if not reads:
        d0 = masked(img)
        if d0:
            reads.append((d0['temp'], d0['humidity'], img, d0['m'])); r['_m'] = d0['m']
    b = os.path.basename(j['image']); dd = os.path.dirname(j['image'])
    try:
        t0 = int(b[:9]); tag = b[9:b.rfind('_')]
        for f in sorted(glob.glob(os.path.join(dd, '*%s_*.jpg' % tag))):
            fb = os.path.basename(f)
            if f != j['image'] and fb[:9].isdigit() and abs(int(fb[:9]) - t0) < 1500:
                im2 = cv2.imread(f)
                d2 = meter_station.read_dial(im2) if im2 is not None else None
                if not (d2 and agrees(im2, d2['m'])) and im2 is not None:
                    rejected += 1 if d2 else 0
                    d2 = masked(im2)
                if d2:
                    reads.append((d2['temp'], d2['humidity'], im2, d2['m']))
    except ValueError:
        pass
    if reads:
        mt = statistics.median_low([x[0] for x in reads]); mh = statistics.median_low([x[1] for x in reads])
        best = min(reads, key=lambda x: abs(x[0] - mt) + abs(x[1] - mh) / 2.0)
        img, r['_m'] = best[2], best[3]
        r['dial'] = dict(r.get('dial') or {}, temp=best[0], humidity=best[1], frames=len(reads), rejected=rejected,
                         all=[(x[0], x[1]) for x in reads])
        k = r.get('kwh')
        r['sentence'] = '电表读数为%skWh+温度%d度、湿度%d%%' % (k['kwh'] if k else '未识别', best[0], best[1])
    else:
        r['_m'] = None; r['dial'] = dict(rejected=rejected)
        k = r.get('kwh')
        r['sentence'] = '电表读数为%skWh+温湿度未识别' % (k['kwh'] if k else '未识别')
    out = os.path.join(OUT, 'g%02d_meter.jpg' % j.get('goal', 0))
    meter_station.draw(img, r, out)
    r.pop('_m', None)
    upload('meter', r['sentence'], out, sub_id='站房',
           extra='kWh票%s' % (r['kwh']['votes'] if r['kwh'] else '-'))
    return dict(r, lines=[r['sentence']], result_image=out)


def job_sign(j, img):
    import sign_route
    r = sign_route.decide(img)
    out = os.path.join(OUT, 'g%02d_sign.jpg' % j.get('goal', 0))
    sign_route.draw(img, r, out)
    r['result_image'] = out
    return r


_trash = {}


BIN_KIND = {'可回收物': ('可回收物', '可回收垃圾桶'), '有害垃圾': ('有害垃圾', '有害垃圾桶'),
            '其他垃圾': ('其他垃圾', '其他垃圾桶'), '厨余垃圾': ('厨余垃圾', '厨余垃圾桶')}
BIN_CLASS = {0: ('可回收物', '打开'), 1: ('可回收物', '关闭'), 2: ('有害垃圾', '打开'), 3: ('有害垃圾', '关闭'),
             4: ('其他垃圾', '打开'), 5: ('其他垃圾', '关闭'), 6: ('厨余垃圾', '打开'), 7: ('厨余垃圾', '关闭')}


def trash_bins(img, cards):
    import trash_cards
    H, W = img.shape[:2]
    bins, weak = detect('bins', img)
    for b in bins + weak:
        b['kind'], b['lid'] = BIN_CLASS.get(b['cls'], ('?', '?'))
    bins.sort(key=lambda b: b['box'][0])

    def owner(c, cand):
        x1, y1, x2, y2 = c['xyxy']
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        best = None
        for b in cand:
            bx1, by1, bx2, by2 = b['box']
            m = 0.10 * (bx2 - bx1)
            if bx1 - m <= cx <= bx2 + m and by1 <= cy <= by2 + 0.35 * (by2 - by1):
                d = abs(cx - (bx1 + bx2) / 2.0)
                if best is None or d < best[0]:
                    best = (d, b)
        return best[1] if best else None
    for c in cards:
        b = owner(c, bins)
        if b is None:
            b = owner(c, [w for w in weak if w['conf'] >= CFG['bins'].get('weak_conf', 0.05)
                          and w['h'] >= CFG['bins'].get('min_h', 0.05)])
            if b is not None:
                b['weak'] = True
                bins.append(b)
        if b is not None:
            c['bin_box'] = b
        else:
            col = trash_cards.bin_color(img, c['xyxy'])
            c['bin_color'] = col
    out = []
    used = set()
    for n, b in enumerate(bins):
        mine = [c for c in cards if c.get('bin_box') is b]
        out.append(dict(kind=b['kind'], lid=b['lid'], box=b['box'], conf=b['conf'],
                        card=max(mine, key=lambda c: c['det_conf']) if mine else None))
        used.update(id(c) for c in mine)
    for c in cards:
        if id(c) in used or not c.get('bin_color'):
            continue
        kind = trash_cards.BIN_OF_COLOR[c['bin_color']]
        out.append(dict(kind=kind, lid=None, box=None, conf=None, card=c))
    out.sort(key=lambda b: (b['box'] or b['card']['xyxy'])[0])
    return out


def trash_sentence(b):
    name = BIN_KIND.get(b['kind'], (b['kind'], b['kind']))[1]
    lid = b['lid'] or '打开'
    s = '%s状态为%s' % (name, lid)
    c = b['card']
    if c:
        s += '，垃圾桶里的垃圾为%s，投放%s' % (c['name'], '正确' if c['category'] == b['kind'] else '错误')
    else:
        s += '，未识别到垃圾'
    return s


def job_trash(j, img):
    import trash_cards
    if 'r' not in _trash:
        _trash['r'] = trash_cards.CardReader()
    cards = [c for c in _trash['r'](img, 0.25) if c['det_conf'] >= 0.5]
    bins = trash_bins(img, cards)
    out = os.path.join(OUT, 'g%02d_trash.jpg' % j.get('goal', 0))
    v = img.copy()
    for b in bins:
        if b['box']:
            x1, y1, x2, y2 = b['box']
            col = (0, 200, 0) if b['lid'] == '打开' else (0, 140, 255)
            cv2.rectangle(v, (x1, y1), (x2, y2), col, 3)
            cv2.putText(v, '%s %s %.2f' % ({'可回收物': 'recycle', '有害垃圾': 'harmful', '其他垃圾': 'other', '厨余垃圾': 'kitchen'}
                        .get(b['kind'], '?'), 'OPEN' if b['lid'] == '打开' else 'CLOSED', b['conf']), (x1, max(25, y1 - 8)), 0, 0.7, col, 2)
        c = b['card']
        if c:
            x1, y1, x2, y2 = c['xyxy']
            ok = c['category'] == b['kind']
            cv2.rectangle(v, (x1, y1), (x2, y2), (0, 200, 0) if ok else (0, 0, 255), 2)
            cv2.putText(v, '%s %.2f %s' % (c['card'], c['cls_conf'], 'OK' if ok else 'WRONG'), (x1, min(v.shape[0] - 8, y2 + 22)), 0, 0.6,
                        (0, 200, 0) if ok else (0, 0, 255), 2)
    cv2.imwrite(out, v)
    lines = [trash_sentence(b) for b in bins]
    for n, (b, s) in enumerate(zip(bins, lines), 1):
        upload('trash', s, out, sub_id='%d号桶' % n,
               extra='桶%.2f 牌%.2f' % (b['conf'] or 0, b['card']['cls_conf'] if b['card'] else 0))
    return dict(cards=cards, bins=bins, lines=lines, result_image=out)


def preload():
    if PRELOADED or not os.environ.get('VISION_PRELOAD'):
        return
    PRELOADED.append(True)
    old = []
    for f in os.environ['VISION_PRELOAD'].split(os.pathsep):
        try:
            for line in open(f, encoding='utf-8'):
                try:
                    old.append(json.loads(line))
                except ValueError:
                    pass
        except OSError as e:
            print('preload %s: %s' % (f, e), file=sys.stderr)
    results[:0] = old


PRELOADED = []


def report():
    preload()
    st = {'A': dict(people=0, non=0, bikes=0), 'B': dict(people=0, non=0, bikes=0)}
    other = []
    merge = CFG['street_bike'].get('merge_m', 0.0)
    kept = []
    for r in results:
        fb = r.get('front_bike') if r.get('task') == 1 and not r.get('superseded') else None
        if not fb:
            continue
        dup = None
        if fb.get('map') and merge > 0:
            for k in kept:
                if k['map'] and ((k['map'][0] - fb['map'][0]) ** 2 + (k['map'][1] - fb['map'][1]) ** 2) ** .5 < merge:
                    yw = fb.get('view_yaw')
                    if yw is not None:
                        dx, dy = fb['map'][0] - k['map'][0], fb['map'][1] - k['map'][1]
                        if abs(-dx * math.sin(yw) + dy * math.cos(yw)) >= CFG['street_bike'].get('merge_across_m', 0.10):
                            continue
                    dup = k
        if dup:
            r['bike_duplicate_of'] = dup['goal']; r['bikes'] = 0
        else:
            kept.append(dict(map=fb.get('map'), goal=r.get('goal')))
    for r in results:
        if r.get('task') == 1 and r.get('street') in st and not r.get('superseded'):
            s = st[r['street']]
            s['people'] += r['residents'] + r['non_residents']; s['non'] += r['non_residents']; s['bikes'] += r['bikes']
        elif r.get('task') not in (1, 2, 3, 4, 5, 7, 8, 9):
            other.append(dict(goal=r.get('goal'), task=r.get('task'), status='pending'))
    total = st['A']['people'] + st['B']['people']
    crowd = '社区内共有%d人，其中A街人数%d人，B街人数%d人' % (total, st['A']['people'], st['B']['people'])
    non_where = [k for k in 'AB' if st[k]['non']]
    if non_where:
        crowd += '，发现' + '，'.join('%d名非社区人员在%s街' % (st[k]['non'], k) for k in non_where)
    else:
        crowd += '，未发现非社区人员'
    bw = CFG['words'].get('bike', '非机动车')
    eb = '，'.join(('%s街区有%d辆%s违停' % (k, st[k]['bikes'], bw)) if st[k]['bikes'] else '%s街区无违停' % k for k in 'AB')
    park = parking_merge(results)
    stitched = [r['park_stitch'] for r in results if r.get('task') == 3 and (r.get('park_stitch') or {}).get('ok')]
    if stitched:
        st_cnt = dict(standing=stitched[-1]['standing'], fallen=stitched[-1]['fallen'])
        if park:
            park = dict(park, method='map_merge', stitch=st_cnt)
        else:
            park = dict(st_cnt, method='stitch')
    if park:
        eb += '，停车区内%s正常%d辆，倒伏%d辆' % (bw, park['standing'], park['fallen'])
    lines = ['社区内共有%d人' % total]
    for k in 'AB':
        lines.append('%s街人数%d人，' % (k, st[k]['people']) +
                     ('发现%d名非社区人员' % st[k]['non'] if st[k]['non'] else '未发现非社区人员'))
    for k in 'AB':
        lines.append(('%s街区有%d辆%s违停' % (k, st[k]['bikes'], bw)) if st[k]['bikes'] else '%s街区无违停' % k)
    if park:
        lines.append('停车区内%s正常%d辆，倒伏%d辆' % (bw, park['standing'], park['fallen']))
    for r in results:
        if r.get('task') in (2, 4, 5, 8, 9):
            lines += r.get('lines', [])
    sign = [r for r in results if r.get('task') == 7]
    if sign:
        lines.append(sign[-1].get('text', ''))
    people_imgs = [r['result_image'] for r in results if r.get('task') == 1 and r.get('result_image') and not r.get('superseded')]
    upload('crowd', crowd, people_imgs[:9], sub_id='社区',
           extra='A街%d站 B街%d站' % (sum(r.get('street') == 'A' for r in results if r.get('task') == 1),
                                    sum(r.get('street') == 'B' for r in results if r.get('task') == 1)))
    bike_imgs = [r['result_image'] for r in results if r.get('task') == 1 and r.get('bikes') and not r.get('superseded')]
    bike_imgs += [stitched[-1]['image']] if stitched else [r['result_image'] for r in results if r.get('task') == 3 and r.get('result_image')]
    upload('ebike', eb, bike_imgs[:9] or None, sub_id='街区与停车区', extra='' if park else '停车区本圈未识别')
    rep = dict(event='vision_report', streets=st, total_people=total, lines=lines, pending=other, parking=park, out_dir=OUT)
    json.dump(dict(rep, results=results), open(os.path.join(OUT, 'report.json'), 'w'), ensure_ascii=False, indent=1)
    return rep


def main():
    import numpy as np
    blank = np.zeros((1080, 1440, 3), np.uint8)
    t = time.time(); detect('people', blank); detect('street_bike', blank)
    for k in ('bins', 'parking'):
        try:
            detect(k, blank)
        except Exception as e:
            print('%s model: %s' % (k, e), file=sys.stderr)
    try:
        import fire_plate
        fire_plate.ocr(); fire_plate.fire_model()
    except Exception as e:
        print('ocr warm-up: %s' % e, file=sys.stderr)
    ref = None
    if not os.environ.get('RC_NO_REFEREE'):
        try:
            import referee
            ref = referee.hello()
        except Exception as e:
            ref = (False, str(e))
    emit(dict(event='vision_ready', seconds=round(time.time() - t, 1), out_dir=OUT,
              referee=dict(ok=ref[0], answer=ref[1]) if ref else None))
    for line in sys.stdin:
        try:
            j = json.loads(line)
        except ValueError:
            continue
        if j.get('cmd') == 'quit':
            try:
                import referee
                referee.flush(4)
            except Exception:
                pass
            break
        if j.get('cmd') == 'report':
            emit(report())
            continue
        t = time.time()
        try:
            img = cv2.imread(j['image'])
            if img is None:
                raise RuntimeError('cannot read ' + j['image'])
            task = int(j.get('task', 0))
            jobs = {1: job_people, 2: job_fire, 3: job_parking, 4: job_trash, 5: job_plate, 7: job_sign, 8: job_temperature, 9: job_meter}
            r = jobs[task](j, img) if task in jobs else dict(status='stored')
        except Exception as e:
            r = dict(error=str(e))
        r.update(event='vision_result', id=j.get('id'), task=j.get('task'), goal=j.get('goal'), line=j.get('line'),
                 image=j.get('image'), seconds=round(time.time() - t, 2))
        results.append(r)
        try:
            with open(os.path.join(OUT, 'results.jsonl'), 'a', encoding='utf-8') as f:
                f.write(json.dumps(r, ensure_ascii=False, default=str) + '\n')
        except (OSError, TypeError, ValueError) as e:
            print('results.jsonl: %s' % e, file=sys.stderr)
        emit(r)


if __name__ == '__main__':
    main()

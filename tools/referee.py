#!/usr/bin/env python3
"""Referee screen upload (official 智慧社区总决赛 接入说明, 11-09).

POST http://<referee>:8080/api/hello   json {"team"}                     - connectivity check, no timing
POST http://<referee>:8080/api/report  multipart: team, task, result, sub_id, extra, images (repeated)
task: crowd / sign / trash / fire / plate / temperature / meter / ebike  (traffic light, parking: not uploaded)

Settings: config/referee.json  {"enabled": true, "host": "http://192.168.1.100:8080", "team": "..."}
  host/team are announced on site - edit the file, nothing else.
Every upload runs in a background thread (never blocks driving) and is logged with the server's
answer to logs/referee/<date>.jsonl; uploaded images are kept next to it.

CLI (station / manual test):
  referee.py hello
  referee.py report TASK RESULT [--sub SUB_ID] [--extra TEXT] [IMAGE ...]
"""
import os, sys, json, time, threading

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG_PATH = os.path.join(ROOT, 'config/referee.json')
TASKS = ('crowd', 'sign', 'trash', 'fire', 'plate', 'temperature', 'meter', 'ebike')
LOG_DIR = os.path.join(ROOT, 'logs/referee')
_threads = []
_lock = threading.Lock()


def cfg():
    c = dict(enabled=False, host='http://192.168.1.100:8080', team='', timeout=6, retries=2)
    try:
        c.update(json.load(open(CFG_PATH, encoding='utf-8')))
    except Exception:
        pass
    if os.environ.get('RC_REFEREE_HOST'):
        c['host'] = os.environ['RC_REFEREE_HOST']
    c['host'] = c['host'].rstrip('/')
    return c


def _log(rec):
    os.makedirs(LOG_DIR, exist_ok=True)
    rec['t'] = time.strftime('%H:%M:%S')
    with _lock:
        with open(os.path.join(LOG_DIR, time.strftime('%Y%m%d') + '.jsonl'), 'a', encoding='utf-8') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')


def hello():
    import requests
    c = cfg()
    try:
        r = requests.post(c['host'] + '/api/hello', json={'team': c['team']}, timeout=3)
        ok = r.status_code == 200
        msg = r.text[:300]
    except Exception as e:
        ok, msg = False, str(e)[:300]
    _log(dict(event='hello', host=c['host'], team=c['team'], ok=ok, answer=msg))
    return ok, msg


def _jpeg(img):
    if img is None:
        return None
    if isinstance(img, str):
        if not os.path.exists(img):
            return None
        if img.lower().endswith(('.jpg', '.jpeg')):
            return open(img, 'rb').read()
        import cv2
        img = cv2.imread(img)
        if img is None:
            return None
    import cv2
    ok, buf = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return buf.tobytes() if ok else None


def report(task, result, img=None, sub_id='', extra=''):
    c = cfg()
    if task not in TASKS:
        _log(dict(event='report_rejected', task=task, result=result, why='unknown task'))
        return None
    if not c.get('enabled'):
        _log(dict(event='report_disabled', task=task, sub_id=sub_id, result=result, extra=extra))
        return None
    imgs = img if isinstance(img, (list, tuple)) else ([img] if img is not None else [])
    prev = _threads[-1] if _threads else None

    def send():
        if prev is not None:
            prev.join(30)
        import requests
        files = []
        for one in imgs:
            b = _jpeg(one)
            if b:
                files.append(('images', ('%d.jpg' % (len(files) + 1), b, 'image/jpeg')))
        data = dict(team=c['team'], task=task, sub_id=sub_id, result=result, extra=extra)
        rec = dict(event='report', host=c['host'], images=len(files), **data)
        for attempt in range(1 + int(c.get('retries', 2))):
            try:
                r = requests.post(c['host'] + '/api/report', data=data, files=files or None, timeout=c.get('timeout', 6))
                rec.update(status=r.status_code, answer=r.text[:300], attempt=attempt + 1)
                if r.status_code < 500:
                    break
            except Exception as e:
                rec.update(status=None, answer=str(e)[:300], attempt=attempt + 1)
            time.sleep(1.0)
        _log(rec)

    t = threading.Thread(target=send, daemon=True)
    t.start()
    _threads.append(t)
    return t


def flush(timeout=8.0):
    end = time.time() + timeout
    for t in list(_threads):
        t.join(max(0.0, end - time.time()))
    return all(not t.is_alive() for t in _threads)


if __name__ == '__main__':
    a = sys.argv[1:]
    if not a or a[0] not in ('hello', 'report'):
        print(__doc__); sys.exit(1)
    if a[0] == 'hello':
        print(json.dumps(dict(zip(('ok', 'answer'), hello())), ensure_ascii=False)); sys.exit(0)
    opt = lambda k: a[a.index(k) + 1] if k in a else ''
    skip = {a.index(k) + 1 for k in ('--sub', '--extra') if k in a} | {a.index(k) for k in ('--sub', '--extra') if k in a}
    rest = [x for n, x in enumerate(a[3:], 3) if n not in skip]
    th = report(a[1], a[2], rest or None, sub_id=opt('--sub'), extra=opt('--extra'))
    ok = flush(15)
    print(json.dumps(dict(sent=th is not None, finished=ok), ensure_ascii=False))

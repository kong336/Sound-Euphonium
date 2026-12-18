#!/usr/bin/env python3
import argparse
import collections
import io
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(os.environ.get('RC_ROOT', '/home/mowen/rc'))
HERE = Path(__file__).resolve().parent
MAP_YAML = ROOT / 'workspace/src/nav_demo/map/map_12_3.yaml'
ROUTES = {'A': ROOT / 'routes/national_a2.json', 'B': ROOT / 'routes/national_b.json'}
DRAFTS = HERE / 'drafts'
TASKS = {0: '过渡点', 1: '社区人员', 2: '楼宇火灾', 3: '电动车', 4: '垃圾桶', 5: '车牌',
         6: '红绿灯', 7: '禁行牌', 8: 'D楼测温', 9: '站房仪表'}

state = {'ros': False, 'updated': 0.}
state_lock = threading.Lock()
DATASET = ROOT / 'dataset'


class Camera:
    IDLE, WARMUP = 60., 1.0

    def __init__(self, width=1440, height=1080):
        self.size = (width, height)
        self.cap = None
        self.frame, self.frame_t, self.opened_t, self.last_use = None, 0., 0., 0.
        self.error = ''
        self.ros_mode, self.ros_since, self.ros_stamp = False, 0., None
        self.cond = threading.Condition()
        threading.Thread(target=self.loop, daemon=True).start()

    def use_ros(self, on):
        self.ros_mode, self.ros_since = on, time.time()
        with self.cond:
            self.frame, self.frame_t = None, 0.
        if on:
            for _ in range(40):
                if self.cap is None:
                    break
                time.sleep(.1)

    def depth_for_capture(self):
        if not self.ros_mode:
            return None, None
        try:
            meta = json.loads((self.SHM / 'meta.json').read_text())
            if abs(meta['depth_stamp'] - meta['color_stamp']) > .25 or time.time() - meta['written'] > 1.5:
                return None, None
            return (self.SHM / 'depth.png').read_bytes(), meta
        except (OSError, ValueError, KeyError):
            return None, None

    SHM = Path('/dev/shm/rc_cam')

    def ros_frame(self):
        import cv2
        try:
            meta = json.loads((self.SHM / 'meta.json').read_text())
            if time.time() - meta['written'] > 1.5:
                return None, None
            frame = cv2.imread(str(self.SHM / 'color.jpg'))
            return (frame, meta) if frame is not None else (None, None)
        except (OSError, ValueError, KeyError):
            return None, None

    def loop(self):
        import cv2
        while True:
            if self.ros_mode:
                if self.cap is not None:
                    self.cap.release()
                    self.cap = None
                frame, meta = self.ros_frame()
                if frame is None:
                    self.error = '相机驱动启动中…' if time.time() - self.ros_since < 20 else '相机驱动没有画面'
                    time.sleep(.2)
                    continue
                if meta['color_stamp'] != self.ros_stamp:
                    self.ros_stamp = meta['color_stamp']
                    with self.cond:
                        if self.frame_t < self.opened_t:
                            self.opened_t = time.time() - self.WARMUP
                        self.frame, self.frame_t, self.error = frame, time.time(), ''
                        self.cond.notify_all()
                time.sleep(.05)
                continue
            if time.time() - self.last_use > self.IDLE:
                if self.cap is not None:
                    self.cap.release()
                    self.cap = None
                    with self.cond:
                        self.frame, self.frame_t = None, 0.
                time.sleep(.2)
                continue
            if self.cap is None:
                dev = rgb_dev()
                if dev is None:
                    self.error = '没找到普通相机（没插好？）'
                    reattach_uvc(); time.sleep(2)
                    continue
                cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0])
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])
                if not cap.isOpened():
                    self.error = '相机打不开（被别的程序占用或没插好）'
                    if rgb_dev() is None:
                        reattach_uvc()
                    time.sleep(2)
                    continue
                self.cap, self.opened_t, self.error = cap, time.time(), ''
                try:
                    subprocess.run(['v4l2-ctl', '-d', dev, '-c', 'exposure_dynamic_framerate=0'], timeout=3,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                except Exception:
                    pass
            ok, frame = self.cap.read()
            if not ok:
                self.error = '相机读不到画面'
                self.cap.release()
                self.cap = None
                with self.cond:
                    self.frame, self.frame_t = None, 0.
                time.sleep(.5)
                continue
            with self.cond:
                self.frame, self.frame_t = frame, time.time()
                self.cond.notify_all()

    def get(self, after=0.):
        self.last_use = time.time()
        deadline = time.time() + 5
        with self.cond:
            while time.time() < deadline:
                if self.frame is not None and self.frame_t > after and self.frame_t > self.opened_t + self.WARMUP:
                    return self.frame, self.frame_t
                self.cond.wait(.2)
        return None, 0.


class IrCamera:
    STALL = 15.

    def __init__(self):
        self.cap, self.frame, self.frame_t, self.last_use, self.error = None, None, 0., 0., ''
        self.cond = threading.Condition()
        threading.Thread(target=self.loop, daemon=True).start()

    @staticmethod
    def find():
        for d in sorted(Path('/sys/class/video4linux').glob('video*'), key=lambda p: int(p.name[5:])):
            try:
                if 'hik' in (d / 'name').read_text().lower() and (d / 'index').read_text().strip() == '0':
                    return '/dev/' + d.name
            except OSError:
                pass
        return None

    @staticmethod
    def usb_reset():
        import fcntl
        for dev in Path('/sys/bus/usb/devices').glob('*'):
            try:
                if (dev / 'idVendor').read_text().strip() != '2bdf' or (dev / 'idProduct').read_text().strip() != '0101':
                    continue
                node = '/dev/bus/usb/%03d/%03d' % (int((dev / 'busnum').read_text()), int((dev / 'devnum').read_text()))
                fd = os.open(node, os.O_WRONLY)
                try:
                    fcntl.ioctl(fd, 0x5514, 0)
                    return True
                finally:
                    os.close(fd)
            except (OSError, ValueError):
                continue
        return False

    def close(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        with self.cond:
            self.frame, self.frame_t = None, 0.

    def loop(self):
        import cv2
        good = time.time()
        while True:
            if self.cap is None:
                dev = self.find()
                if dev is None:
                    self.error = '没找到红外相机（没插好？）'
                    time.sleep(1)
                    continue
                cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 240)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 320)
                if not cap.isOpened():
                    self.error = '红外相机打不开（被别的程序占用？）'
                    time.sleep(1)
                    continue
                self.cap, good, self.fresh = cap, time.time(), True
                if self.error == '' or self.frame is None and not self.error.startswith('红外相机没有画面'):
                    self.error = '红外相机连接中…'
            try:
                ok, frame = self.cap.read()
            except cv2.error:
                ok, frame = False, None
            if not ok or frame is None:
                if time.time() - good > (40 if getattr(self, 'fresh', False) else 5):
                    self.close()
                    self.error = '红外相机没有画面：请拔插红外 USB（插好后约几秒恢复）'
                    time.sleep(1)
                    good = time.time()
                else:
                    time.sleep(.05)
                continue
            good, self.error, self.fresh = time.time(), '', False
            with self.cond:
                self.frame, self.frame_t = frame, time.time()
                self.cond.notify_all()

    def get(self, after=0.):
        self.last_use = time.time()
        deadline = time.time() + 4
        with self.cond:
            while time.time() < deadline:
                if self.frame is not None and self.frame_t > after:
                    return self.frame, self.frame_t
                self.cond.wait(.2)
        return None, 0.


def rgb_dev():
    import glob
    for pat in ('/dev/v4l/by-id/*Orbbec*RGB*video-index0', '/dev/v4l/by-id/*DaBai*video-index0'):
        hit = sorted(glob.glob(pat))
        if hit:
            return os.path.realpath(hit[0])
    for v in sorted(glob.glob('/sys/class/video4linux/video*')):
        try:
            if 'Orbbec' in open(v + '/name').read() and open(v + '/index').read().strip() == '0':
                return '/dev/' + os.path.basename(v)
        except OSError:
            pass
    return None


def reattach_uvc():
    import fcntl
    import struct
    for dev in Path('/sys/bus/usb/devices').glob('*'):
        try:
            if (dev / 'idVendor').read_text().strip() != '2bc5' or (dev / 'idProduct').read_text().strip() != '0561':
                continue
            node = '/dev/bus/usb/%03d/%03d' % (int((dev / 'busnum').read_text()), int((dev / 'devnum').read_text()))
            fd = os.open(node, os.O_RDWR)
        except (OSError, ValueError):
            continue
        try:
            for ifno in (0, 1):
                try:
                    fcntl.ioctl(fd, 0xC0105512, bytearray(struct.pack('iiP', ifno, 0x5517, 0)))
                except OSError:
                    pass
        finally:
            os.close(fd)
    time.sleep(1.5)
    return rgb_dev() is not None


camera = Camera()
ir_camera = IrCamera()
STREAM_GEN = {}
if rgb_dev() is None:
    reattach_uvc()


def capture(request):
    import cv2
    line, waypoint = request.get('line', 'A'), request.get('waypoint')
    task = int(request.get('task', 0))
    frames, spacing = int(request.get('frames', 3)), float(request.get('spacing', .25))
    label = re.sub(r'[^\w\-]', '_', request.get('label', '') or TASKS.get(task, 'x'))
    day = DATASET / time.strftime('%Y%m%d')
    day.mkdir(parents=True, exist_ok=True)
    with state_lock:
        pose = state.get('pose')
    saved, after = [], time.time() - 0.15
    for k in range(frames):
        frame, after = camera.get(after)
        if frame is None:
            break
        stamp = time.strftime('%H%M%S', time.localtime(after)) + '%03d' % int(after % 1 * 1000)
        name = '%s_%s%s_t%d_%s_%d.jpg' % (stamp, line, waypoint if waypoint is not None else 'x', task, label, k)
        cv2.imwrite(str(day / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        saved.append(name)
        row = {'file': name, 'time': after, 'line': line, 'waypoint': waypoint, 'task': task,
               'label': label, 'pose': pose, 'source': request.get('source', 'manual'),
               'size': [frame.shape[1], frame.shape[0]]}
        depth, meta = camera.depth_for_capture()
        if depth is not None:
            dname = name[:-4] + '_depth.png'
            (day / dname).write_bytes(depth)
            row.update(depth=dname, depth_size=meta.get('depth_size'), depth_registered_to_color=True,
                       camera_info=meta.get('info'))
        with (day / 'index.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
        time.sleep(spacing)
    return {'saved': saved, 'dir': str(day.relative_to(ROOT)), 'error': camera.error if not saved else '',
            'depth': camera.ros_mode}


def dataset_summary():
    days = []
    for day in sorted(DATASET.glob('2*')) if DATASET.exists() else []:
        files = list(day.glob('*.jpg'))
        days.append({'day': day.name, 'images': len(files),
                     'mb': round(sum(f.stat().st_size for f in files) / 1e6, 1)})
    return days


def load_map():
    meta = {}
    for line in MAP_YAML.read_text().splitlines():
        if ':' in line:
            key, value = line.split(':', 1)
            meta[key.strip()] = value.strip()
    resolution = float(meta['resolution'])
    origin = [float(v) for v in meta['origin'].strip('[]').split(',')[:2]]
    image = Image.open(meta['image'])
    pixels = np.array(image)
    height = pixels.shape[0]
    known = np.argwhere(pixels != 205)
    (top, left), (bottom, right) = known.min(0), known.max(0)
    pad = 40
    top, left = max(0, top - pad), max(0, left - pad)
    bottom, right = min(pixels.shape[0] - 1, bottom + pad), min(pixels.shape[1] - 1, right + pad)
    crop = image.crop((left, top, right + 1, bottom + 1)).convert('L')
    buffer = io.BytesIO()
    crop.save(buffer, 'PNG', optimize=True)
    info = {'resolution': resolution,
            'x_min': origin[0] + left * resolution,
            'y_max': origin[1] + (height - top) * resolution,
            'width': crop.width, 'height': crop.height,
            'file': str(Path(meta['image']).name)}
    return buffer.getvalue(), info


MAP_PNG, MAP_INFO = load_map()


def normalize(points):
    out = []
    for n, p in enumerate(points, 1):
        out.append({'index': n, 'x': float(p['x']), 'y': float(p['y']), 'yaw': float(p['yaw']),
                    'task': int(p.get('task', 0)), 'name': p.get('name', ''), 'note': p.get('note', '')})
    return out


def read_route(line):
    path = ROUTES[line]
    formal = normalize(json.loads(path.read_text(encoding='utf-8'))['waypoints']) if path.exists() else []
    draft_path = DRAFTS / (line + '.json')
    draft = json.loads(draft_path.read_text(encoding='utf-8')) if draft_path.exists() else None
    return {'formal': formal, 'draft': draft, 'file': str(path.relative_to(ROOT)),
            'exists': path.exists()}


def progress():
    logs = sorted((ROOT / 'logs').glob('patrol_*.log'), key=lambda p: p.stat().st_mtime)
    logs = [p for p in logs if not re.search(r'_(nav|writer|console)\.log$', p.name)]
    if not logs:
        return None
    path = logs[-1]
    with path.open('rb') as f:
        f.seek(max(0, path.stat().st_size - 16384))
        lines = f.read().decode('utf-8', 'replace').splitlines()
    result = {'log': path.name, 'age': time.time() - path.stat().st_mtime}
    for line in reversed(lines):
        if line.startswith('Stopped:') and 'stopped' not in result:
            result['stopped'] = line[8:].strip()
        if '"logical_goal_started"' in line:
            try:
                event = json.loads(line)
                result.update(goal=event['goal'], of=event['of'])
            except ValueError:
                pass
            break
        if '"phase_started"' in line and 'mode' not in result:
            try:
                event = json.loads(line)
                result['mode'] = event['mode']
            except ValueError:
                pass
    return result


def master_up():
    with socket.socket() as s:
        s.settimeout(.3)
        return s.connect_ex(('127.0.0.1', 11311)) == 0


class Nav:

    def __init__(self):
        self.launch = self.agent = self.cam = self.cam_bridge = None
        self.status = {'phase': 'off', 'msg': '导航未启动'}
        self.lock = threading.Lock()
        self.lock_io = threading.Lock()

    def running(self):
        return self.agent is not None and self.agent.poll() is None

    def foreign(self):
        for path in Path('/proc').iterdir():
            if not path.name.isdigit():
                continue
            try:
                args = (path / 'cmdline').read_bytes().split(b'\0')
            except OSError:
                continue
            if any(b'aic26_ws' in a or b'dingjie_ws' in a or a.endswith(b'patrol_national_a2.py') for a in args):
                return True
        return False

    def start(self):
        with self.lock:
            if self.running():
                return {'ok': True, 'msg': '已经在运行'}
            if master_up():
                return {'ok': False, 'msg': '已有 ROS 在运行（巡检或别的队），不接管'}
            if self.foreign():
                return {'ok': False, 'msg': '发现别的队或巡检程序在运行，不启动'}
            (ROOT / 'logs').mkdir(exist_ok=True)
            self.launch = subprocess.Popen(
                [str(ROOT / 'bin/roslaunch_compat'), '-p', '11311', str(ROOT / 'launch/patrol_national_a.launch')],
                stdin=subprocess.DEVNULL, stdout=open(ROOT / 'logs/station_nav_launch.log', 'wb'),
                stderr=subprocess.STDOUT, start_new_session=True)
            for _ in range(60):
                if master_up():
                    break
                time.sleep(.25)
            camera.use_ros(True)
            self.cam = subprocess.Popen(
                ['roslaunch', 'orbbec_camera', 'dabai_dcw2.launch', 'color_width:=1440', 'color_height:=1080',
                 'depth_registration:=true', 'enable_ir:=false', 'enable_point_cloud:=false'],
                stdin=subprocess.DEVNULL, stdout=open(ROOT / 'logs/station_camera_driver.log', 'wb'),
                stderr=subprocess.STDOUT, start_new_session=True)
            self.cam_bridge = subprocess.Popen(
                [sys.executable, '-u', str(HERE / 'cam_ros.py')], stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL, stderr=open(ROOT / 'logs/station_cam_ros.log', 'wb'), start_new_session=True)
            env = os.environ.copy()
            try:
                last = json.loads(LAST_POSE.read_text())
                if time.time() - last['time'] < 180:
                    env['RC_INIT_POSE'] = ','.join(str(v) for v in last['pose'])
            except (OSError, ValueError, KeyError):
                pass
            self.agent = subprocess.Popen(
                [sys.executable, '-u', str(HERE / 'nav_agent.py')], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=open(ROOT / 'logs/station_nav_agent.log', 'wb'), start_new_session=True)
            threading.Thread(target=self.read, args=(self.agent,), daemon=True).start()
            self.status = {'phase': 'starting', 'msg': '导航启动中（约 20 s，车别动）'}
            return {'ok': True}

    def read(self, proc):
        for line in proc.stdout:
            try:
                self.status = json.loads(line)
            except ValueError:
                pass
        self.status = {'phase': 'off', 'msg': '导航代理已退出（看 logs/station_nav_agent.log）'}

    def send(self, cmd):
        if not self.running():
            return {'ok': False, 'msg': '导航没启动'}
        with self.lock_io:
            self.agent.stdin.write((json.dumps(cmd) + '\n').encode())
            self.agent.stdin.flush()
        return {'ok': True}

    def stop(self):
        import signal
        with self.lock:
            if self.agent is not None and self.agent.poll() is None:
                try:
                    self.agent.stdin.close()
                except Exception:
                    pass
                try:
                    self.agent.wait(8)
                except subprocess.TimeoutExpired:
                    os.killpg(self.agent.pid, signal.SIGINT)
                    self.agent.wait(5)
            for p in (self.cam_bridge, self.cam, self.launch):
                if p is not None and p.poll() is None:
                    os.killpg(p.pid, signal.SIGINT)
                    try:
                        p.wait(15)
                    except subprocess.TimeoutExpired:
                        os.killpg(p.pid, signal.SIGTERM)
            if rgb_dev() is None:
                reattach_uvc()
            camera.use_ros(False)
            self.agent = self.launch = self.cam = self.cam_bridge = None
            self.status = {'phase': 'off', 'msg': '导航已关闭'}
            return {'ok': True}


nav = Nav()


class Lane:

    def __init__(self):
        self.on_until, self.result = 0., {}
        threading.Thread(target=self.loop, daemon=True).start()

    def loop(self):
        import cv2
        sys.path.insert(0, str(ROOT / 'tools'))
        import lane_detect as ld
        last = 0.
        while True:
            if time.time() > self.on_until:
                time.sleep(.2)
                continue
            camera.last_use = time.time()
            frame, t = camera.get(last)
            if frame is None:
                continue
            last = t
            small = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_AREA)
            try:
                res, _, _ = ld.detect(small)
            except Exception as e:
                res = {'error': str(e)}
            self.result = dict(res, t=t)


lane = Lane()


LAST_POSE = HERE / 'last_pose.json'
_last_saved = [0.]


def remember_pose(pose):
    if pose and time.time() - _last_saved[0] > 2:
        _last_saved[0] = time.time()
        try:
            LAST_POSE.write_text(json.dumps({'pose': pose, 'time': time.time()}))
        except OSError:
            pass


scope_buf = collections.deque()


def bridge_loop():
    while True:
        if not master_up():
            with state_lock:
                state.clear()
                state.update(ros=False, updated=time.time())
            time.sleep(2)
            continue
        child = subprocess.Popen([sys.executable, '-u', str(HERE / 'ros_bridge.py')],
                                 stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        for line in child.stdout:
            try:
                data = json.loads(line)
            except ValueError:
                continue
            samples = data.pop('scope', [])
            with state_lock:
                state.clear()
                state.update(data, ros=True, updated=time.time())
                scope_buf.extend(samples)
                while scope_buf and scope_buf[0][0] < time.time() - 30:
                    scope_buf.popleft()
            remember_pose(data.get('pose'))
        child.wait()
        time.sleep(1)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, body, kind='application/json', code=200):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split('?')[0]
        if path in ('/', '/index.html'):
            self.send((HERE / 'index.html').read_bytes(), 'text/html; charset=utf-8')
        elif path == '/api/map.png':
            self.send(MAP_PNG, 'image/png')
        elif path == '/api/meta':
            self.send({'map': MAP_INFO, 'tasks': TASKS})
        elif path == '/api/routes':
            self.send({line: read_route(line) for line in ROUTES})
        elif path == '/api/camera.jpg':
            import cv2
            frame, _ = camera.get(time.time() - 1.)
            if frame is None:
                return self.send({'error': camera.error or '没有画面'}, code=503)
            small = cv2.resize(frame, (480, int(480 * frame.shape[0] / frame.shape[1])))
            self.send(cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes(), 'image/jpeg')
        elif path == '/api/camera.mjpg':
            import cv2
            self.send_response(200)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            after, ip = 0., self.client_address[0]
            gen = STREAM_GEN[ip] = STREAM_GEN.get(ip, 0) + 1
            try:
                while STREAM_GEN.get(ip) == gen:
                    frame, t = camera.get(after)
                    if frame is None:
                        time.sleep(.3)
                        continue
                    after = t
                    small = cv2.resize(frame, (640, int(640 * frame.shape[0] / frame.shape[1])))
                    jpg = cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()
                    self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n' % len(jpg)
                                     + jpg + b'\r\n')
                    time.sleep(.08)
            except (BrokenPipeError, ConnectionResetError, OSError):
                return
        elif path == '/api/ir.mjpg':
            import cv2
            self.send_response(200)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            after, ip = 0., self.client_address[0]
            gen = STREAM_GEN[ip] = STREAM_GEN.get(ip, 0) + 1
            try:
                while STREAM_GEN.get(ip) == gen:
                    frame, t = ir_camera.get(after)
                    if frame is None:
                        time.sleep(.3)
                        continue
                    after = t
                    jpg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
                    self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n' % len(jpg)
                                     + jpg + b'\r\n')
                    time.sleep(.1)
            except (BrokenPipeError, ConnectionResetError, OSError):
                return
        elif path == '/api/ir.status':
            self.send({'error': ir_camera.error, 'age': round(time.time() - ir_camera.frame_t, 1) if ir_camera.frame_t else None})
        elif path == '/api/shots':
            from urllib.parse import parse_qs, urlparse
            q = parse_qs(urlparse(self.path).query)
            want = q.get('day', [time.strftime('%Y%m%d')])[0]
            days = sorted(DATASET.glob('2*')) if want == 'all' else [DATASET / want]
            rows = []
            for day in days:
                idx = day / 'index.jsonl'
                if not idx.exists():
                    continue
                for line in idx.open(encoding='utf-8', errors='replace'):
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    if r.get('pose') and (day / r['file']).exists():
                        rows.append({'day': day.name, 'file': r['file'], 'pose': r['pose'], 'label': r.get('label', ''),
                                     'waypoint': r.get('waypoint'), 'line': r.get('line'), 'time': r.get('time')})
            self.send(rows)
        elif path.startswith('/api/shot/'):
            import cv2
            from urllib.parse import unquote
            parts = unquote(path[len('/api/shot/'):]).split('/')
            if len(parts) != 2 or not re.fullmatch(r'\d{8}', parts[0]) or '..' in parts[1] or not parts[1].endswith('.jpg'):
                return self.send({'error': 'bad name'}, code=400)
            f = DATASET / parts[0] / parts[1]
            if not f.exists():
                return self.send({'error': 'not found'}, code=404)
            im = cv2.imread(str(f))
            small = cv2.resize(im, (640, int(640 * im.shape[0] / im.shape[1])))
            self.send(cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes(), 'image/jpeg')
        elif path == '/api/dataset':
            self.send(dataset_summary())
        elif path == '/api/trace':
            traces = sorted((ROOT / 'logs').glob('patrol_*_trace.jsonl'), key=lambda p: p.stat().st_mtime)
            points = []
            if traces:
                last = None
                for line in traces[-1].open(errors='replace'):
                    try:
                        sample = json.loads(line)
                    except ValueError:
                        continue
                    pose = sample.get('tf_pose')
                    if pose and (last is None or abs(pose[0] - last[0]) + abs(pose[1] - last[1]) > .01):
                        points.append([round(pose[0], 3), round(pose[1], 3), sample.get('goal')])
                        last = pose
            self.send({'file': traces[-1].name if traces else None,
                       'age': time.time() - traces[-1].stat().st_mtime if traces else None, 'points': points})
        elif path == '/api/scope':
            from urllib.parse import parse_qs, urlparse
            since = float((parse_qs(urlparse(self.path).query).get('since') or ['0'])[0])
            with state_lock:
                rows = [r for r in scope_buf if r[0] > since]
            self.send({'now': time.time(), 'rows': rows})
        elif path == '/api/lane':
            lane.on_until = time.time() + 3
            self.send(lane.result)
        elif path == '/api/state':
            with state_lock:
                snapshot = dict(state)
            snapshot['progress'] = progress()
            snapshot['nav'] = nav.status
            snapshot['camera'] = camera.error
            snapshot['stale'] = time.time() - snapshot.get('updated', 0) > 2
            self.send(snapshot)
        else:
            self.send({'error': 'not found'}, code=404)

    def do_POST(self):
        if self.path == '/api/capture':
            request = json.loads(self.rfile.read(int(self.headers['Content-Length'])) or b'{}')
            return self.send(capture(request))
        if self.path == '/api/ir/shot':
            import cv2
            request = json.loads(self.rfile.read(int(self.headers.get('Content-Length') or 0)) or b'{}')
            frame, t = ir_camera.get(time.time() - 1.)
            if frame is None:
                return self.send({'ok': False, 'error': ir_camera.error or '红外没有画面'})
            day = DATASET / 'ir' / time.strftime('%Y%m%d')
            day.mkdir(parents=True, exist_ok=True)
            label = re.sub(r'[^\w一-鿿-]+', '_', request.get('label') or 'ir')[:40]
            name = '%s_%s.png' % (time.strftime('%H%M%S'), label)
            cv2.imwrite(str(day / name), frame)
            rgb, _ = camera.get(time.time() - 1.)
            if rgb is not None:
                cv2.imwrite(str(day / name.replace('.png', '_rgb.jpg')), rgb, [cv2.IMWRITE_JPEG_QUALITY, 92])
            with state_lock:
                pose = state.get('pose')
            with open(day / 'index.jsonl', 'a', encoding='utf-8') as f:
                f.write(json.dumps({'file': name, 't': t, 'label': label, 'pose': pose}, ensure_ascii=False) + '\n')
            return self.send({'ok': True, 'file': 'ir/%s/%s' % (day.name, name)})
        if self.path.startswith('/api/nav/'):
            length = int(self.headers.get('Content-Length') or 0)
            request = json.loads(self.rfile.read(length) or b'{}') if length else {}
            action = self.path[len('/api/nav/'):]
            if action == 'start':
                return self.send(nav.start())
            if action == 'stop':
                return self.send(nav.stop())
            if action == 'halt':
                return self.send(nav.send({'cmd': 'halt'}))
            if action == 'vel':
                try:
                    v = {k: float(request.get(k, 0)) for k in ('vx', 'vy', 'wz')}
                except ValueError:
                    return self.send({'ok': False, 'msg': 'bad vel'}, code=400)
                return self.send(nav.send(dict(cmd='vel', **v)))
            if action in ('goto', 'initpose'):
                try:
                    x, y, yaw = float(request['x']), float(request['y']), float(request['yaw'])
                except (KeyError, ValueError):
                    return self.send({'ok': False, 'msg': '缺 x/y/yaw'}, code=400)
                if not (-1.0 < x < 4.5 and -1.0 < y < 4.5):
                    return self.send({'ok': False, 'msg': '目标在场地外'}, code=400)
                return self.send(nav.send({'cmd': action, 'x': x, 'y': y, 'yaw': yaw}))
            return self.send({'error': 'not found'}, code=404)
        match = re.fullmatch(r'/api/draft/([AB])', self.path)
        if not match:
            return self.send({'error': 'not found'}, code=404)
        points = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        DRAFTS.mkdir(exist_ok=True)
        (DRAFTS / (match.group(1) + '.json')).write_text(
            json.dumps(normalize(points), ensure_ascii=False, indent=1), encoding='utf-8')
        self.send({'saved': len(points)})

    def do_DELETE(self):
        match = re.fullmatch(r'/api/draft/([AB])', self.path)
        if not match:
            return self.send({'error': 'not found'}, code=404)
        (DRAFTS / (match.group(1) + '.json')).unlink(missing_ok=True)
        self.send({'deleted': True})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8780)
    parser.add_argument('--host', default='0.0.0.0')
    args = parser.parse_args()
    import signal

    def quit_(*_):
        raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM, quit_)
    threading.Thread(target=bridge_loop, daemon=True).start()
    print('上位机 http://%s:%d' % (args.host, args.port), flush=True)
    try:
        ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()
    finally:
        nav.stop()


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""A26 with direct in-place turns (national_a2)."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
MAX_RESUMES = int(os.environ.get('RC_MAX_RESUMES', '2'))


def interrupt(*args):
    raise KeyboardInterrupt()


def stop(process, sig):
    if process is None or process.poll() is not None:
        return
    os.killpg(process.pid, sig)
    try:
        process.wait(timeout=12)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=8)


def preflight(profile):
    try:
        from urllib.parse import urlparse
        p = json.loads((ROOT / ('profiles/' + profile + '.json')).read_text())
        ref = json.loads((ROOT / 'config/referee.json').read_text())
        u = urlparse(ref.get('host', ''))
        ok = False
        if u.hostname:
            with socket.socket() as s:
                s.settimeout(1.0)
                ok = s.connect_ex((u.hostname, u.port or 80)) == 0
        local = u.hostname in ('127.0.0.1', 'localhost')
        print('裁判：%s  %s%s' % (ref.get('host'), '能连上' if ok else '连不上（结果不会上传）',
                                '  ← 这是车上的假裁判，到现场要换成 config/referee.json.site' if local else ''), flush=True)
        h = p.get('holonomic', {})
        print('走法：%s，直道 %.2f m/s，原地转上限 %.1f rad/s；识别 %s；仪表对准 %s' % (
            '边走边转' if h.get('enabled') else '停下转向', p['segment_pd']['speed'], p['direct_turn']['max'],
            '开' if p.get('vision', {}).get('enabled') else '关', '开' if p.get('meter_aim', {}).get('enabled') else '关'), flush=True)
        for name, dev in (('雷达', '/dev/lslidar'), ('IMU', '/dev/imu'), ('底盘', '/dev/carserial')):
            if not os.path.exists(dev):
                print('注意：%s %s 不存在' % (name, dev), flush=True)
        with socket.socket() as s:
            s.settimeout(1.0)
            if s.connect_ex(('127.0.0.1', 8780)) != 0:
                print('注意：拍照服务（station，端口 8780）没在运行，识别拿不到照片', flush=True)
            else:
                import glob, urllib.request
                if not glob.glob('/dev/v4l/by-id/*Orbbec*RGB*video-index0'):
                    print('注意：没找到普通相机（Orbbec RGB），识别会没有照片', flush=True)
                try:
                    st = json.loads(urllib.request.urlopen('http://127.0.0.1:8780/api/state', timeout=3).read())
                    if st.get('camera'):
                        print('注意：相机现在不正常：%s' % st['camera'], flush=True)
                    ir = json.loads(urllib.request.urlopen('http://127.0.0.1:8780/api/ir.status', timeout=3).read())
                    if ir.get('error'):
                        print('注意：红外：%s' % ir['error'], flush=True)
                except Exception as e:
                    print('注意：问不到拍照服务的相机状态：%s' % e, flush=True)
    except Exception as e:
        print('开跑前状态检查出错（不影响运行）：%s' % e, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', choices=['national_a2', 'national_b', 'national_a2_fast', 'national_b_fast', 'national_a2_quiet', 'national_b_quiet', 'national_a2_pwm_quiet', 'national_a2_pwm', 'national_a2_pwm_roll', 'national_a2_corner', 'national_b_corner', 'national_a2_holo', 'national_b_holo', 'national_a2_holo_quiet', 'national_b_holo_quiet', 'national_a2_holo_nosign'], nargs='?', default='national_a2_holo')
    args = parser.parse_args()
    lock = open('/tmp/mowen_rc_oneclick.lock', 'a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with socket.socket() as check:
        check.settimeout(.5)
        if check.connect_ex(('127.0.0.1', 11311)) == 0:
            raise RuntimeError('已有ROS服务运行，请先确认由谁启动；本入口不接管其他队伍。')
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():
            continue
        try:
            arguments = (path / 'cmdline').read_bytes().split(b'\0')
        except OSError:
            continue
        if any(a.endswith(b'/newt.py') or b'aic26_ws' in a for a in arguments):
            raise RuntimeError('已有底盘控制或另一队工程运行。')
    for name in ('run', 'logs'):
        (ROOT / name).mkdir(exist_ok=True)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, interrupt)
    nav = runner = None
    try:
        print('配置：%s。正在初始化导航，不做起点匹配度门槛检查。' % args.profile, flush=True)
        preflight(args.profile)
        with (ROOT / ('logs/patrol_' + args.profile + '_nav.log')).open('w') as log:
            nav = subprocess.Popen([
                str(ROOT / 'bin/roslaunch_compat'), '-p', '11311',
                str(ROOT / 'launch/patrol_national_a.launch')],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True)
        (ROOT / 'run/patrol_nav.pid').write_text(str(nav.pid))
        time.sleep(3)
        print('导航已启动，开始%s巡检。Ctrl+C停车。' % args.profile, flush=True)
        result_path = ROOT / ('run/patrol_' + args.profile + '_result.json')
        progress = ROOT / ('run/patrol_' + args.profile + '_progress.json')
        progress.unlink(missing_ok=True)
        resumes = 0
        while True:
            result_path.unlink(missing_ok=True)
            env = dict(os.environ, RC_SUPERVISED='1')
            if resumes:
                env['RC_RESUME'] = '1'
            with (ROOT / ('logs/patrol_' + args.profile + '.log')).open('a' if resumes else 'w') as log:
                runner = subprocess.Popen([
                    '/usr/bin/python3', '-u', str(ROOT / 'controllers/patrol_national_a2.py'), args.profile],
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env)
            (ROOT / 'run/patrol_runner.pid').write_text(str(runner.pid))
            code = runner.wait()
            try:
                result = json.loads(result_path.read_text())
            except (OSError, ValueError):
                result = {'error': '主流程异常退出（返回码 %s，没有结果文件）' % code}
            if result.get('completed'):
                break
            if result.get('interrupted') or resumes >= MAX_RESUMES:
                raise RuntimeError(result.get('error') or '本圈未完成')
            subprocess.run(['timeout', '1', 'rostopic', 'pub', '-r', '10', '/cmd_vel', 'geometry_msgs/Twist', '{}'],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            resumes += 1
            print('主流程出错：%s。第 %d 次自动接着跑（不重新定位）。' % (result.get('error'), resumes), flush=True)
            time.sleep(1)
        print('26项完成，已停车。' + ('（中途自动接续 %d 次）' % resumes if resumes else ''), flush=True)
        subprocess.run(['/usr/bin/python3', str(ROOT / 'tools/lane_learn.py'), args.profile], timeout=60)
    finally:
        stop(runner, signal.SIGINT)
        stop(nav, signal.SIGINT)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('已请求停车。', flush=True)
        sys.exit(130)
    except Exception as error:
        print(str(error), file=sys.stderr, flush=True)
        sys.exit(1)

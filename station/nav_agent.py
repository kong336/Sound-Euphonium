#!/usr/bin/env python3
import json
import math
import os
import select
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import actionlib
import rospy
import tf
from actionlib_msgs.msg import GoalStatus
from dynamic_reconfigure.client import Client
from geometry_msgs.msg import PoseWithCovarianceStamped, Twist
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
from std_srvs.srv import Empty

ROOT = Path(os.environ.get('RC_ROOT', '/home/mowen/rc'))
PROFILE = json.loads((ROOT / 'profiles/national_a2.json').read_text(encoding='utf-8'))
SPEED = float(os.environ.get('RC_GOTO_SPEED', '0.30'))
GOAL_TIMEOUT = 60.

rospy.init_node('rc_station_nav', anonymous=False, disable_signals=True)
pub = rospy.Publisher('/cmd_vel', Twist, queue_size=1)
init_pub = rospy.Publisher('/initialpose', PoseWithCovarianceStamped, queue_size=1, latch=True)
listener = tf.TransformListener()
latest = {}
covs = []
rospy.Subscriber('/vel_raw', Twist, lambda m: latest.update(feedback_at=time.time()), queue_size=1)
rospy.Subscriber('/amcl_pose', PoseWithCovarianceStamped, lambda m: covs.append(m.pose.covariance), queue_size=1)
client = actionlib.SimpleActionClient('move_base', MoveBaseAction)
status = {'phase': 'starting', 'msg': '等待 move_base', 'target': None, 'result': None}
lock = threading.Lock()
writer = dwa = amcl_cfg = None
dwa_original = amcl_original = None
stopping = False


def say(**kw):
    with lock:
        status.update(kw)


def zero(n=10):
    for _ in range(n):
        pub.publish(Twist())
        time.sleep(.05)


def quat(yaw):
    return tf.transformations.quaternion_from_euler(0, 0, yaw)


def localize(x, y, yaw, sigma_xy, sigma_yaw):
    s = PROFILE['start_localize']
    init = PoseWithCovarianceStamped()
    init.header.frame_id = 'map'
    init.header.stamp = rospy.Time.now()
    init.pose.pose.position.x, init.pose.pose.position.y = x, y
    q = quat(yaw)
    o = init.pose.pose.orientation
    o.x, o.y, o.z, o.w = q
    c = [0.] * 36
    c[0] = c[7] = sigma_xy ** 2
    c[35] = sigma_yaw ** 2
    init.pose.covariance = c
    init_pub.publish(init)
    time.sleep(.5)
    nomotion = rospy.ServiceProxy('/request_nomotion_update', Empty)
    amcl_cfg.update_configuration(s['tight_laser'])
    del covs[:]
    for n in range(s['max_updates']):
        nomotion()
        time.sleep(.1)
        if n >= 20 and covs and math.sqrt(covs[-1][0]) < s['done_xy'] and math.sqrt(covs[-1][35]) < s['done_yaw']:
            break
    amcl_cfg.update_configuration(s['drive_laser'])
    for _ in range(s['settle_updates']):
        nomotion()
        time.sleep(.1)


def pose():
    t, q = listener.lookupTransform('map', 'base_footprint', rospy.Time(0))
    return [t[0], t[1], tf.transformations.euler_from_quaternion(q)[2]]


def setup():
    global writer, dwa, amcl_cfg, dwa_original, amcl_original
    if not client.wait_for_server(rospy.Duration(40)):
        raise RuntimeError('move_base 没起来')
    dwa = Client('/move_base/DWAPlannerROS', timeout=5)
    now = dwa.get_configuration(timeout=5)
    changes = dict(PROFILE.get('dwa_overrides', {}))
    changes.update({'xy_goal_tolerance': 0.04, 'yaw_goal_tolerance': 0.05, 'max_vel_x': SPEED, 'min_vel_x': -0.05,
                    'max_vel_trans': SPEED, 'max_vel_theta': 1.0, 'max_vel_y': 0., 'min_vel_y': 0.})
    dwa_original = {k: now[k] for k in changes if k in now}
    dwa.update_configuration({k: v for k, v in changes.items() if k in now})
    amcl_cfg = Client('/amcl', timeout=5)
    a = amcl_cfg.get_configuration(timeout=5)
    s = PROFILE['start_localize']
    amcl_original = {k: a[k] for k in list(s['tight_laser']) + list(s['drive_laser']) if k in a}
    env = os.environ.copy()
    env['CAR_SERIAL_PORT'] = '/dev/carserial'
    writer = subprocess.Popen(['/usr/bin/python3', str(ROOT / 'workspace/src/car_bringup/scripts/newt.py')], env=env,
                              stdin=subprocess.DEVNULL, stdout=open(ROOT / 'logs/station_nav_writer.log', 'wb'),
                              stderr=subprocess.STDOUT, start_new_session=True)
    time.sleep(1)
    zero(15)
    if time.time() - latest.get('feedback_at', 0) > 1.:
        raise RuntimeError('底盘没有速度回传（底盘没上电或串口不对）')
    listener.waitForTransform('map', 'base_footprint', rospy.Time(0), rospy.Duration(8))
    s = PROFILE['start_localize']
    init = os.environ.get('RC_INIT_POSE')
    if init:
        x, y, yaw = [float(v) for v in init.split(',')]
        say(phase='localizing', msg='按上次位置 (%.2f, %.2f) 重新定位（车别动）' % (x, y))
        localize(x, y, yaw, .08, .12)
    else:
        say(phase='localizing', msg='起点定位中（车别动）')
        localize(0., 0., 0., s['sigma_xy'], s['sigma_yaw'])
    say(phase='idle', msg='就绪：点地图选目标')


def cleanup():
    global stopping
    stopping = True
    try:
        client.cancel_all_goals()
    except Exception:
        pass
    zero(10)
    if writer is not None and writer.poll() is None:
        os.killpg(writer.pid, signal.SIGINT)
        try:
            writer.wait(5)
        except subprocess.TimeoutExpired:
            os.killpg(writer.pid, signal.SIGTERM)
    try:
        if dwa and dwa_original:
            dwa.update_configuration(dwa_original)
        if amcl_cfg and amcl_original:
            amcl_cfg.update_configuration(amcl_original)
    except Exception:
        pass


def goto(x, y, yaw):
    goal = MoveBaseGoal()
    goal.target_pose.header.frame_id = 'map'
    goal.target_pose.header.stamp = rospy.Time.now()
    goal.target_pose.pose.position.x, goal.target_pose.pose.position.y = x, y
    o = goal.target_pose.pose.orientation
    o.x, o.y, o.z, o.w = quat(yaw)
    client.send_goal(goal)
    say(phase='moving', msg='前往 (%.2f, %.2f, %d°)' % (x, y, round(math.degrees(yaw))), target=[x, y, yaw], result=None,
        started=time.time())


TELEOP = {'v': (0., 0., 0.), 'at': 0., 'active': False}
TELEOP_MAX = (0.35, 0.25, 1.2)


def teleop_loop():
    while not stopping:
        if TELEOP['active']:
            if time.time() - TELEOP['at'] > .35:
                TELEOP['active'] = False
                zero(3)
            else:
                m = Twist()
                m.linear.x, m.linear.y, m.angular.z = TELEOP['v']
                pub.publish(m)
        time.sleep(.05)


def teleop(vx, vy, wz):
    vx = max(-TELEOP_MAX[0], min(TELEOP_MAX[0], vx))
    vy = max(-TELEOP_MAX[1], min(TELEOP_MAX[1], vy))
    wz = max(-TELEOP_MAX[2], min(TELEOP_MAX[2], wz))
    if status['phase'] == 'moving':
        client.cancel_all_goals()
        say(phase='idle', msg='手动驾驶中（已取消导航目标）', result='manual')
    elif status['phase'] == 'idle' and status.get('result') != 'manual':
        say(msg='手动驾驶中', result='manual')
    TELEOP['v'], TELEOP['at'] = (vx, vy, wz), time.time()
    TELEOP['active'] = vx != 0 or vy != 0 or wz != 0 or TELEOP['active']


def watch():
    while not stopping:
        with lock:
            phase, started = status['phase'], status.get('started', 0)
        if phase == 'moving':
            state = client.get_state()
            if state == GoalStatus.SUCCEEDED:
                zero(4)
                p = pose()
                t = status['target']
                err = math.hypot(p[0] - t[0], p[1] - t[1])
                say(phase='idle', msg='已到达，误差 %.1f cm。可以拍照' % (err * 100), result='arrived')
            elif state in (GoalStatus.ABORTED, GoalStatus.REJECTED, GoalStatus.LOST):
                zero(4)
                say(phase='idle', msg='move_base 放弃了这个目标（可能被挡住）', result='failed')
            elif time.time() - started > GOAL_TIMEOUT:
                client.cancel_all_goals()
                zero(4)
                say(phase='idle', msg='超过 %d s 没到，已停车' % GOAL_TIMEOUT, result='timeout')
        out = dict(status)
        try:
            out['pose'] = [round(v, 4) for v in pose()]
        except Exception:
            pass
        out.pop('started', None)
        print(json.dumps(out, ensure_ascii=False), flush=True)
        time.sleep(.2)


def main():
    signal.signal(signal.SIGINT, lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))
    signal.signal(signal.SIGTERM, lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))
    threading.Thread(target=watch, daemon=True).start()
    threading.Thread(target=teleop_loop, daemon=True).start()
    try:
        setup()
        while True:
            ready, _, _ = select.select([sys.stdin], [], [], .5)
            if not ready:
                if writer.poll() is not None:
                    raise RuntimeError('底盘发送器退出了')
                continue
            line = sys.stdin.readline()
            if not line:
                break
            try:
                c = json.loads(line)
            except ValueError:
                continue
            if c.get('cmd') == 'vel':
                if status['phase'] in ('idle', 'moving'):
                    teleop(float(c['vx']), float(c['vy']), float(c['wz']))
                continue
            if c.get('cmd') == 'halt':
                TELEOP['active'] = False
                client.cancel_all_goals()
                zero(10)
                say(phase='idle', msg='已停车', result='halted')
            elif c.get('cmd') == 'goto':
                if status['phase'] not in ('idle', 'moving'):
                    continue
                goto(float(c['x']), float(c['y']), float(c['yaw']))
            elif c.get('cmd') == 'initpose':
                client.cancel_all_goals()
                zero(6)
                say(phase='localizing', msg='按指定位置重新定位（车别动）', target=None)
                localize(float(c['x']), float(c['y']), float(c['yaw']), .10, .15)
                say(phase='idle', msg='定位完成')
    except KeyboardInterrupt:
        pass
    except Exception as e:
        say(phase='error', msg=str(e))
        time.sleep(.5)
    finally:
        cleanup()
        say(phase='stopped', msg='导航代理已退出')
        time.sleep(.3)


if __name__ == '__main__':
    main()

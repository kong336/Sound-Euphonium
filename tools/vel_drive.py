#!/usr/bin/env python3
import os
import struct
import threading
import time

import rospy
import serial
from geometry_msgs.msg import Twist

TIMEOUT = float(os.environ.get('VEL_DRIVE_TIMEOUT', '0.5'))
lock = threading.Lock()
state = dict(last=time.monotonic(), moving=False, zeros=0)


def frame(vx, vy, wz):
    vals = [int(v * 1000) & 0xffff for v in (vx, vy, wz)]
    return b'\xAA\xBB\x0A\x12\x02' + struct.pack('<HHH', *vals) + b'\x00'


def send(ser, data):
    with lock:
        for b in data:
            ser.write(bytes((b,)))
            time.sleep(0.0004)


def main():
    ser = serial.Serial(os.environ.get('CAR_SERIAL_PORT', '/dev/carserial'), 115200, timeout=5)
    print('serial', ser.is_open, 'timeout', TIMEOUT, flush=True)
    for b in b'\x11' + b'\x00' * 8:
        ser.write(bytes((b,)))
        time.sleep(0.001)

    def cb(m):
        send(ser, frame(m.linear.x, m.linear.y, m.angular.z))
        state.update(last=time.monotonic(), moving=bool(m.linear.x or m.linear.y or m.angular.z), zeros=0)

    rospy.init_node('cmd_vel_listener')
    rospy.Subscriber('/cmd_vel', Twist, cb, queue_size=1)
    stops = 0
    while not rospy.is_shutdown():
        time.sleep(0.1)
        if time.monotonic() - state['last'] > TIMEOUT and (state['moving'] or 0 < state['zeros'] < 3):
            if state['moving']:
                stops += 1
                print('watchdog stop %d: no /cmd_vel for %.2f s' % (stops, time.monotonic() - state['last']), flush=True)
            send(ser, frame(0, 0, 0))
            state.update(moving=False, zeros=state['zeros'] + 1)


if __name__ == '__main__':
    main()

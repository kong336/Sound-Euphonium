#!/usr/bin/env bash
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source /opt/ros/noetic/setup.bash
source "$HERE/../workspace/devel/setup.bash"
export ROS_MASTER_URI=http://127.0.0.1:11311 ROS_IP=127.0.0.1 ROS_HOSTNAME=127.0.0.1 RC_ROOT="$(dirname "$HERE")"
if [ -f "$HERE/station.pid" ] && grep -qs server.py "/proc/$(cat "$HERE/station.pid")/cmdline"; then
  echo "上位机已经在运行 (PID $(cat "$HERE/station.pid"))"; exit 0
fi
nohup /usr/bin/python3 -u "$HERE/server.py" "$@" > "$HERE/station.log" 2>&1 &
echo $! > "$HERE/station.pid"
sleep 2; cat "$HERE/station.log"

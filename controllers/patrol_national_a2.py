import os,sys,json,time,math,threading,subprocess
from pathlib import Path
from segment_guidance import segment_error
import rospy,actionlib,tf
from geometry_msgs.msg import Twist,PoseWithCovarianceStamped
from sensor_msgs.msg import Imu
from move_base_msgs.msg import MoveBaseAction,MoveBaseGoal
from dynamic_reconfigure.client import Client
def segment_pd_command(start,end,v,feedback,profile,seg):
 settings=profile['segment_pd'];dx,dy=end[0]-start[0],end[1]-start[1]
 length=math.hypot(dx,dy);tx,ty=dx/length,dy/length;nx,ny=-ty,tx
 heading=math.atan2(ty,tx)+(math.pi if seg.get('reverse') else 0.);heading_error=math.atan2(math.sin(heading-v[2]),math.cos(heading-v[2]))
 c,s=math.cos(v[2]),math.sin(v[2])
 world_feedback=(c*feedback[0]-s*feedback[1],s*feedback[0]+c*feedback[1])
 cross=(v[0]-start[0])*nx+(v[1]-start[1])*ny
 cross_velocity=world_feedback[0]*nx+world_feedback[1]*ny
 along=(end[0]-v[0])*tx+(end[1]-v[1])*ty
 a=profile['linear_braking'];lag=profile['response_lag']
 braking=math.sqrt((a*lag)**2+2*a*abs(along))-a*lag
 if settings.get('predictive'):
  pred=max(0.,abs(along)-abs(feedback[0])*settings.get('brake_lag',lag))
  braking=min(math.sqrt(2*a*pred),settings['along_gain']*pred)
 tolerance=seg.get('xy_tolerance',profile['xy_tolerance'])
 speed=min(seg.get('speed',settings.get('speed',profile['linear_max'])),settings['along_gain']*abs(along),braking)
 if abs(along)>tolerance:speed=max(speed,settings['min_speed'])
 if seg.get('exit_speed') and along>0:speed=max(speed,min(seg['exit_speed'],seg.get('speed',settings.get('speed',profile['linear_max']))))
 travel=math.copysign(speed,along)
 predicted=cross+lag*cross_velocity
 steer_max=settings['steer_max']
 far=settings.get('steer_far')
 if far and abs(predicted)>far['cross']:steer_max=far['max']
 steer=max(-steer_max,min(steer_max,-settings['steer_gain']*predicted))
 if travel<0:steer=-steer
 heading_error=math.atan2(math.sin(heading+steer-v[2]),math.cos(heading+steer-v[2]))
 vx,vy=(-travel if seg.get('reverse') else travel),0.
 dl=settings.get('drive_lateral')
 if dl and abs(travel)>=dl['min_speed'] and abs(predicted)>dl['on']:
  lateral=max(-dl['max'],min(dl['max'],-dl['gain']*predicted))
  if abs(lateral)<dl['min']:lateral=math.copysign(dl['min'],lateral)
  vy=-s*(nx*lateral)+c*(ny*lateral)
  vx+=c*(nx*lateral)+s*(ny*lateral)
 omega=settings['heading_gain']*heading_error-settings['heading_damping']*feedback[2]
 omega=max(-profile['angular_max'],min(profile['angular_max'],omega))
 if math.hypot(end[0]-v[0],end[1]-v[1])<=tolerance:vx=vy=0.
 return [vx,vy,omega],dict(cross_error=cross,heading_error=heading_error,along_error=along,steer=steer)

def holonomic_command(start,end,v,feedback,profile,seg,target_yaw):
 st=profile['segment_pd'];h=profile['holonomic']
 dx,dy=end[0]-start[0],end[1]-start[1];length=math.hypot(dx,dy);tx,ty=dx/length,dy/length;nx,ny=-ty,tx
 if h.get('ends_only'):
  along_left=(end[0]-v[0])*tx+(end[1]-v[1])*ty
  travel_yaw=math.atan2(ty,tx)+(math.pi if seg.get('reverse') else 0.)
  left_turn=abs(math.atan2(math.sin(target_yaw-travel_yaw),math.cos(target_yaw-travel_yaw)))
  zone=h['end_zone_base']+h['end_zone_per_rad']*left_turn
  if along_left>zone:target_yaw=travel_yaw
 c,s=math.cos(v[2]),math.sin(v[2]);lag=profile['response_lag']
 world_feedback=(c*feedback[0]-s*feedback[1],s*feedback[0]+c*feedback[1])
 cross=(v[0]-start[0])*nx+(v[1]-start[1])*ny
 predicted=cross+lag*(world_feedback[0]*nx+world_feedback[1]*ny)
 along=(end[0]-v[0])*tx+(end[1]-v[1])*ty
 final_yaw=target_yaw;ff=0.
 if h.get('timed') and seg.get('dpsi') is not None:
  fin=max(.02,length-h.get('finish_before',.08));x_=min(1.,max(0.,(length-along)/fin))
  target_yaw=seg['start_yaw']+seg['dpsi']*x_
  if x_<1.:ff=seg['dpsi']/fin*max(0.,world_feedback[0]*tx+world_feedback[1]*ty)
 a=profile['linear_braking'];braking=math.sqrt((a*lag)**2+2*a*abs(along))-a*lag
 tolerance=seg.get('xy_tolerance',profile['xy_tolerance'])
 speed=min(seg.get('speed',st['speed']),st['along_gain']*abs(along),braking)
 if h.get('timed') and seg.get('dpsi'):speed=min(speed,h.get('turn_fit',.8)*h['turn_max']*fin/abs(seg['dpsi']))
 if abs(along)>tolerance:speed=max(speed,st['min_speed'])
 travel=math.copysign(speed,along)
 lateral=max(-h['lateral_max'],min(h['lateral_max'],-h['cross_gain']*predicted))
 path=math.atan2(ty,tx);steer=0.
 for base in (path,path+math.pi):
  if abs(math.atan2(math.sin(final_yaw-base),math.cos(final_yaw-base)))<h['aligned']:
   steer=max(-st['steer_max'],min(st['steer_max'],-st['steer_gain']*predicted))
   if travel<0:steer=-steer
 yaw_error=math.atan2(math.sin(target_yaw+steer-v[2]),math.cos(target_yaw+steer-v[2]))
 omega=max(-h['turn_max'],min(h['turn_max'],ff+h['heading_gain']*yaw_error-st['heading_damping']*feedback[2]))
 guard=False;g=h.get('line_guard')
 if g and omega:
  rel=v[2]-math.atan2(ty,tx)
  reach=lambda r:max(abs(cross+px*math.sin(r)+py*math.cos(r)) for px,py in g['footprint'])
  now_m=g['half']-reach(rel);next_m=g['half']-reach(rel+omega*g.get('look',.25))
  if next_m<g['margin'] and next_m<now_m:omega=0.;guard=True
 allowed=max(h['min_translation'],h['wheel_budget']-h['arm']*abs(omega))
 total=math.hypot(travel,lateral)
 if total>allowed:travel*=allowed/total;lateral*=allowed/total
 wx,wy=tx*travel+nx*lateral,ty*travel+ny*lateral
 ahead=v[2]+feedback[2]*lag;ca,sa=math.cos(ahead),math.sin(ahead)
 vx,vy=ca*wx+sa*wy,-sa*wx+ca*wy
 if abs(along)<=tolerance:vx=vy=0.
 return [vx,vy,omega],dict(cross_error=cross,heading_error=yaw_error,along_error=along,steer=steer,line_guard=guard)

class CollisionCheck:
 def __init__(self,profile):
  import numpy as np
  from nav_msgs.msg import OccupancyGrid
  self.np=np;self.s=profile['collision'];self.points=None
  fp=rospy.get_param('/move_base/local_costmap/footprint')
  if isinstance(fp,str):import ast;fp=ast.literal_eval(fp)
  fp=self.np.array(fp,dtype=float)
  m=self.s['margin'];self.box=(fp[:,0].min()-m,fp[:,0].max()+m,fp[:,1].min()-m,fp[:,1].max()+m)
  self.ignore=[tuple(b) for b in self.s.get('ignore_body',[])]
  if self.s.get('source')=='scan':
   from sensor_msgs.msg import LaserScan
   self.laser=None;self.frame='base_footprint'
   rospy.Subscriber('/scan',LaserScan,self.scan,queue_size=1)
  else:rospy.Subscriber('/move_base/local_costmap/costmap',OccupancyGrid,self.grid,queue_size=1)
 def scan(self,m):
  np=self.np
  if self.laser is None:
   try:
    t,q=listener.lookupTransform('base_footprint',m.header.frame_id,rospy.Time(0))
    self.laser=(t[0],t[1],tf.transformations.euler_from_quaternion(q)[2])
   except Exception:return
  lx,ly,lyaw=self.laser
  r=np.asarray(m.ranges,dtype=float);a=m.angle_min+np.arange(len(r))*m.angle_increment+lyaw
  ok=np.isfinite(r)&(r>=m.range_min)&(r<1.0)
  self.points=np.stack([lx+np.cos(a[ok])*r[ok],ly+np.sin(a[ok])*r[ok]],1)
 def grid(self,g):
  np=self.np;data=np.asarray(g.data,dtype=np.int16).reshape(g.info.height,g.info.width)
  rows,cols=np.nonzero(data>=self.s['lethal'])
  r=g.info.resolution;o=g.info.origin.position
  self.points=np.stack([o.x+(cols+.5)*r,o.y+(rows+.5)*r],1);self.frame=g.header.frame_id
 def free_time(self,command):
  points=self.points
  if points is None or not len(points):return self.s['horizon']
  np=self.np;t,q=listener.lookupTransform(self.frame,'base_footprint',rospy.Time(0))
  x,y,yaw=t[0],t[1],tf.transformations.euler_from_quaternion(q)[2]
  near=points[np.hypot(points[:,0]-x,points[:,1]-y)<.6]
  if len(near) and self.ignore:
   c,s=math.cos(yaw),math.sin(yaw);dx,dy=near[:,0]-x,near[:,1]-y
   bx,by=c*dx+s*dy,-s*dx+c*dy;keep=np.ones(len(near),bool)
   for x0,x1,y0,y1 in self.ignore:keep&=~((bx>=x0)&(bx<=x1)&(by>=y0)&(by<=y1))
   near=near[keep]
  if not len(near):return self.s['horizon']
  vx,vy,w=command;dt=self.s['step'];steps=int(round(self.s['horizon']/dt))
  for k in range(steps+1):
   c,s=math.cos(yaw),math.sin(yaw);dx,dy=near[:,0]-x,near[:,1]-y
   bx,by=c*dx+s*dy,-s*dx+c*dy
   if np.any((bx>self.box[0])&(bx<self.box[1])&(by>self.box[2])&(by<self.box[3])):return k*dt
   x+=(c*vx-s*vy)*dt;y+=(s*vx+c*vy)*dt;yaw+=w*dt
  return self.s['horizon']

ROOT=Path(os.environ.get('RC_ROOT','/home/mowen/rc'))
PROFILE_NAME=sys.argv[1] if len(sys.argv)>1 else 'national_a'
PROFILE=json.loads((ROOT/'profiles'/(PROFILE_NAME+'.json')).read_text())
CAPTURE=os.environ.get('RC_CAPTURE')=='1' or PROFILE.get('capture',{}).get('enabled',False)
import signal
def interrupted(*args):raise KeyboardInterrupt()
for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,interrupted)
rospy.init_node('rc_corner_trial',anonymous=False,disable_signals=True)
listener=tf.TransformListener()
latest={};samples=[];events=[];writer=None;config=None;original=None;handle=None
pub=rospy.Publisher('/cmd_vel',Twist,queue_size=1)
def pose(m):
 p=m.pose.pose;q=p.orientation
 latest['pose']=[p.position.x,p.position.y,tf.transformations.euler_from_quaternion([q.x,q.y,q.z,q.w])[2]]
def vel(key,m):
 latest[key]=[m.linear.x,m.linear.y,m.angular.z]
 if key=='feedback':latest['feedback_at']=time.time()
subs=[rospy.Subscriber('/amcl_pose',PoseWithCovarianceStamped,pose,queue_size=1),rospy.Subscriber('/vel_raw',Twist,lambda m:vel('feedback',m),queue_size=1),rospy.Subscriber('/cmd_vel',Twist,lambda m:vel('command',m),queue_size=1),rospy.Subscriber('/wit/imu',Imu,lambda m:latest.update(imu_w=m.angular_velocity.z,imu_at=time.time()),queue_size=1)]
def yaw_rate():
 return latest['imu_w'] if time.time()-latest.get('imu_at',0)<.5 else latest['feedback'][2]
client=actionlib.ActionClient('move_base',MoveBaseAction)
trace_file=open(ROOT/('logs/patrol_'+PROFILE_NAME+'_trace.jsonl'),'a' if os.environ.get('RC_RESUME')=='1' else 'w',buffering=1)
summary={'completed':False,'route':PROFILE['route'],'profile':PROFILE_NAME,'events':events,'completed_goals':[]}
try:
 if not client.wait_for_server(rospy.Duration(30)):raise RuntimeError('No move_base')
 config=Client('/move_base/DWAPlannerROS',timeout=5);current=config.get_configuration(timeout=5)
 changes={'xy_goal_tolerance':PROFILE['xy_tolerance'],'yaw_goal_tolerance':PROFILE['yaw_tolerance'],'max_vel_x':PROFILE['linear_max'],'min_vel_x':-.05,'max_vel_trans':PROFILE['linear_max'],'max_vel_theta':PROFILE['angular_max'],'max_vel_y':0.,'min_vel_y':0.}
 changes.update(PROFILE.get('dwa_overrides',{}))
 original={k:current[k] for k in changes};config.update_configuration(changes)
 summary['temporary_dwa']=changes;summary['original_dwa']=original
 env=os.environ.copy();env['CAR_SERIAL_PORT']='/dev/carserial'
 if PROFILE.get('chassis_backend')=='pwm':
  env['PWM_DRIVE_CFG']=json.dumps(PROFILE.get('pwm_drive',{}));env['PWM_DRIVE_LOG']=str(ROOT/('logs/pwm_drive_'+PROFILE_NAME+'.jsonl'))
  chassis=str(ROOT/'tools/pwm_drive.py')
 elif PROFILE.get('chassis_backend')=='vel':chassis=str(ROOT/'tools/vel_drive.py')
 else:chassis=str(ROOT/'workspace/src/car_bringup/scripts/newt.py')
 def kill_stale(pidfile,marker):
  f=ROOT/'run'/pidfile
  try:
   pid=int(f.read_text());cmd=Path('/proc/%d/cmdline'%pid).read_bytes()
   if marker.encode() in cmd:
    os.kill(pid,signal.SIGINT if 'bag' in pidfile else signal.SIGTERM);time.sleep(1)
    if Path('/proc/%d/cmdline'%pid).exists() and marker.encode() in Path('/proc/%d/cmdline'%pid).read_bytes():os.kill(pid,signal.SIGKILL)
    print(json.dumps(dict(event='stale_stopped',what=pidfile,pid=pid)),flush=True)
  except (OSError,ValueError):pass
 if os.environ.get('RC_RESUME')=='1':
  kill_stale('chassis_control.pid',chassis);kill_stale('patrol_bag.pid','rosbag')
 def chassis_start():
  global writer
  writer=subprocess.Popen(['/usr/bin/python3',chassis],env=env,stdin=subprocess.DEVNULL,stdout=open(ROOT/('logs/patrol_'+PROFILE_NAME+'_writer.log'),'ab'),stderr=subprocess.STDOUT,start_new_session=True)
  (ROOT/'run/chassis_control.pid').write_text(str(writer.pid))
 chassis_start();time.sleep(1)
 for _ in range(15):pub.publish(Twist());time.sleep(.05)
 if time.time()-latest.get('feedback_at',0)>1.:raise RuntimeError('No fresh chassis velocity feedback before navigation')
 listener.waitForTransform('map','base_footprint',rospy.Time(0),rospy.Duration(8))
 collision=CollisionCheck(PROFILE)
 PROGRESS=ROOT/('run/patrol_'+PROFILE_NAME+'_progress.json')
 RESUME=json.loads(PROGRESS.read_text()) if os.environ.get('RC_RESUME')=='1' and PROGRESS.exists() else None
 if os.environ.get('RC_RESUME')!='1':PROGRESS.unlink(missing_ok=True)
 summary['resumed']=bool(RESUME)
 from std_srvs.srv import Empty
 if RESUME is None:
  s=PROFILE['start_localize'];covs=[]
  rospy.Subscriber('/amcl_pose',PoseWithCovarianceStamped,lambda m:covs.append(m.pose.covariance),queue_size=1)
  init=PoseWithCovarianceStamped();init.header.frame_id='map';init.header.stamp=rospy.Time.now()
  init.pose.pose.orientation.w=1.;c=[0.]*36;c[0]=c[7]=s['sigma_xy']**2;c[35]=s['sigma_yaw']**2;init.pose.covariance=c
  rospy.Publisher('/initialpose',PoseWithCovarianceStamped,queue_size=1,latch=True).publish(init);time.sleep(.5)
  rospy.wait_for_service('/request_nomotion_update',5);nomotion=rospy.ServiceProxy('/request_nomotion_update',Empty)
  amcl_config=Client('/amcl',timeout=5);amcl_now=amcl_config.get_configuration(timeout=5)
  amcl_original={k:amcl_now[k] for k in list(s['tight_laser'])+list(s['drive_laser'])}
  summary['amcl_original']=amcl_original;amcl_config.update_configuration(s['tight_laser'])
  for n in range(s['max_updates']):
   nomotion();time.sleep(.1)
   if n>=20 and covs and math.sqrt(covs[-1][0])<s['done_xy'] and math.sqrt(covs[-1][7])<s['done_xy'] and math.sqrt(covs[-1][35])<s['done_yaw']:break
  amcl_config.update_configuration(s['drive_laser'])
  for _ in range(s['settle_updates']):nomotion();time.sleep(.1)
  time.sleep(.3);t,q=listener.lookupTransform('map','base_footprint',rospy.Time(0))
  start=dict(event='start_localized',updates=n+1,pose=[t[0],t[1],tf.transformations.euler_from_quaternion(q)[2]],
             std=[math.sqrt(covs[-1][i]) for i in (0,7,35)] if covs else None)
  summary['start_localized']=start;print(json.dumps(start),flush=True)
 else:
  if RESUME.get('amcl_original'):summary['amcl_original']=RESUME['amcl_original']
  t,q=listener.lookupTransform('map','base_footprint',rospy.Time(0))
  print(json.dumps(dict(event='resumed',attempt=RESUME.get('attempt',0)+1,next_k=RESUME['next_k'],route=RESUME['route'],
                        pose=[t[0],t[1],tf.transformations.euler_from_quaternion(q)[2]])),flush=True)
 def measured():
  if writer is not None and writer.poll() is not None:
   print(json.dumps(dict(event='chassis_restarted',exit=writer.returncode)),flush=True)
   events.append(dict(event='chassis_restarted',exit=writer.returncode));chassis_start();time.sleep(.5)
  t,q=listener.lookupTransform('map','base_footprint',rospy.Time(0));latest['tf_pose']=[t[0],t[1],tf.transformations.euler_from_quaternion(q)[2]]
  y=latest['tf_pose'][2]
  if TURN['last'] is not None:TURN['acc']+=math.atan2(math.sin(y-TURN['last']),math.cos(y-TURN['last']))
  TURN['last']=y
  return latest['tf_pose']
 TURN={'acc':0.,'last':None,'sign':0.}
 def turn_amount(cur,target):
  d=math.atan2(math.sin(target-cur),math.cos(target-cur))
  if abs(d)>math.pi-.35 and TURN['sign']:
   want=-TURN['sign']
   if d*want<0:d+=want*2*math.pi
  if abs(d)>.5:TURN['sign']=math.copysign(1.,d)
  return d
 def feedback_wait():
  if time.time()-latest.get('feedback_at',0)<=1.:return
  started=time.monotonic();print(json.dumps(dict(event='feedback_lost')),flush=True)
  while time.time()-latest.get('feedback_at',0)>1.:
   pub.publish(Twist())
   if time.monotonic()-started>6:raise RuntimeError('Chassis velocity feedback interrupted')
   if rospy.is_shutdown():raise RuntimeError('ROS stopped')
   time.sleep(.1)
  events.append(dict(event='feedback_back',seconds=round(time.monotonic()-started,2)))
  print(json.dumps(events[-1]),flush=True)
 def error(a,b):return abs(math.atan2(math.sin(a-b),math.cos(a-b)))
 def phase(i,x,y,yaw,mode,segment_start=None):
  global handle
  speed=PROFILE['garage_speed'] if i==PROFILE['garage_goal_index'] else PROFILE['linear_max']
  angular_limit=PROFILE['turn_angular_max'] if mode=='turn' else PROFILE['angular_max']
  if mode=='turn':
   v=measured();x,y=v[:2];config.update_configuration({'max_vel_x':0.,'min_vel_x':0.,'max_vel_y':0.,'min_vel_y':0.,'max_vel_theta':angular_limit,'yaw_goal_tolerance':PROFILE['yaw_tolerance'],'sim_time':PROFILE['dwa_overrides']['sim_time']})
  else:config.update_configuration({'max_vel_x':speed,'min_vel_x':-.05,'max_vel_trans':speed,'min_vel_y':-PROFILE['lateral_max'],'max_vel_y':PROFILE['lateral_max'],'max_vel_theta':angular_limit,'yaw_goal_tolerance':PROFILE['move_yaw_tolerance'],'sim_time':PROFILE['dwa_overrides']['sim_time']})
  cap=speed if mode=='move' else angular_limit;last_cap_update=0.;last_trace_update=0.
  g=MoveBaseGoal();g.target_pose.header.frame_id='map';g.target_pose.header.stamp=rospy.Time.now()
  g.target_pose.pose.position.x=x;g.target_pose.pose.position.y=y
  q=tf.transformations.quaternion_from_euler(0,0,yaw)
  g.target_pose.pose.orientation.x,g.target_pose.pose.orientation.y,g.target_pose.pose.orientation.z,g.target_pose.pose.orientation.w=q
  started=time.monotonic();heading_reached=False;handle=client.send_goal(g)
  print(json.dumps({'event':'phase_started','goal':i,'mode':mode,'target':[x,y,yaw]}),flush=True)
  while handle.get_comm_state()!=actionlib.CommState.DONE:
   if time.time()-latest.get('feedback_at',0)>1.:
    handle.cancel();raise RuntimeError('Chassis velocity feedback interrupted')
   v=measured();sample=dict(t=time.time(),goal=i,mode=mode,**latest)
   samples.append(sample)
   if time.monotonic()-last_trace_update>=.2:
    trace_file.write(json.dumps(sample)+'\n');last_trace_update=time.monotonic()
   if PROFILE['braking_profile'] and time.monotonic()-last_cap_update>=.2:
    if mode=='move':
     distance=math.hypot(x-v[0],y-v[1]);a=PROFILE['linear_braking'];lag=PROFILE['response_lag']
     new_cap=max(PROFILE['linear_near'],min(speed,math.sqrt((a*lag)**2+2*a*max(0.,distance-.03))-a*lag))
     latest['segment_guidance']=segment_error(segment_start,(x,y),v)
     limits={'max_vel_x':new_cap,'max_vel_trans':new_cap,
             'sim_time':PROFILE['approach_sim_time'] if distance<PROFILE['approach_radius'] else PROFILE['dwa_overrides']['sim_time']}
    else:
     remaining=max(0.,error(v[2],yaw)-PROFILE['response_lag']*abs(latest.get('feedback',[0,0,0])[2])-.015)
     new_cap=max(PROFILE['angular_near'],min(angular_limit,math.sqrt(2*PROFILE['angular_braking']*remaining)))
     limits={'max_vel_theta':new_cap}
    if mode=='move' or abs(new_cap-cap)>=.02:
     config.update_configuration(limits);cap=new_cap
    last_cap_update=time.monotonic()
   if mode=='turn' and error(v[2],yaw)<=PROFILE['yaw_tolerance']:
    handle.cancel();heading_reached=True;break
   if time.monotonic()-started>70:handle.cancel();raise RuntimeError('Goal timeout '+str(i))
   if rospy.is_shutdown():raise RuntimeError('ROS stopped')
   time.sleep(1./PROFILE['loop_hz'])
  planner_status=handle.get_goal_status()
  status=planner_status
  for _ in range(max(1,round(PROFILE['dwell_s']/.05))):pub.publish(Twist());time.sleep(.05)
  v=measured();entry={'goal':i,'mode':mode,'target':[x,y,yaw],'status':status,'planner_status':planner_status,'heading_reached':heading_reached,'seconds':round(time.monotonic()-started,2),'measured':dict(latest)}
  events.append(entry);print(json.dumps(entry),flush=True)
  if status!=3 and not heading_reached:raise RuntimeError('Goal failed '+str(i)+' '+mode)
  if mode=='turn' and error(v[2],yaw)>PROFILE['settled_yaw_tolerance']:raise RuntimeError('Turn not aligned after settling at '+str(i))
 def lateral_fix(i,start,end,yaw,tolerance):
  s=PROFILE['segment_pd'];dx,dy=end[0]-start[0],end[1]-start[1];n=math.hypot(dx,dy);nx,ny=-dy/n,dx/n
  started=time.monotonic()
  while time.monotonic()-started<s['lateral_timeout']:
   v=measured();cross=(v[0]-end[0])*nx+(v[1]-end[1])*ny
   if abs(cross)<=tolerance:break
   speed=-math.copysign(max(s['lateral_min'],min(s['lateral_max'],s['cross_gain']*abs(cross))),cross)
   wx,wy=nx*speed,ny*speed;c,sn=math.cos(v[2]),math.sin(v[2])
   msg=Twist();msg.linear.x=c*wx+sn*wy;msg.linear.y=-sn*wx+c*wy
   msg.angular.z=max(-.5,min(.5,s['heading_gain']*math.atan2(math.sin(yaw-v[2]),math.cos(yaw-v[2]))))
   pub.publish(msg);time.sleep(1./PROFILE['loop_hz'])
  for _ in range(3):pub.publish(Twist());time.sleep(.05)
  v=measured();print(json.dumps(dict(event='lateral_fix',goal=i,cross=(v[0]-end[0])*nx+(v[1]-end[1])*ny,seconds=round(time.monotonic()-started,2))),flush=True)
 def pd_phase(i,x,y,yaw,segment_start,seg,target=None,rolling=False):
  if handle is not None and handle.get_comm_state()!=actionlib.CommState.DONE:
   handle.cancel()
   while handle.get_comm_state()!=actionlib.CommState.DONE:time.sleep(.05)
  started=time.monotonic();last_trace=0.;tolerance=seg.get('xy_tolerance',PROFILE['xy_tolerance'])
  if target is not None and PROFILE.get('holonomic',{}).get('timed'):
   y0=measured()[2];seg=dict(seg,start_yaw=y0,dpsi=turn_amount(y0,target))
  lead=seg.get('finish_lead')
  ab=seg.get('arrive_bias',PROFILE.get('arrive_bias',0.)) if (not lead and not seg.get('reverse') and tolerance>=.04) else 0.
  _L=math.hypot(x-segment_start[0],y-segment_start[1])
  aim=(x+ab*(x-segment_start[0])/_L,y+ab*(y-segment_start[1])/_L) if (ab and _L>.1) else (x,y)
  mode='holonomic' if target is not None else 'direct_pd'
  print(json.dumps({'event':'phase_started','goal':i,'mode':mode,'rolling':rolling,'corner':bool(lead),'target':[x,y,yaw if target is None else target]}),flush=True)
  while True:
   feedback_wait()
   v=measured()
   feedback=list(latest['feedback']);feedback[2]=yaw_rate()
   if rolling and target is None and error(v[2],yaw)<=PROFILE['corners']['align']:
    rolling=False;print(json.dumps(dict(event='corner_aligned',goal=i,seconds=round(time.monotonic()-started,2))),flush=True)
   if rolling and target is None:command,diagnostic=holonomic_command(segment_start,aim,v,feedback,PROFILE,seg,yaw)
   elif target is None:command,diagnostic=segment_pd_command(segment_start,aim,lane_adjust(i,segment_start,(x,y),v,seg),feedback,PROFILE,seg)
   else:command,diagnostic=holonomic_command(segment_start,aim,lane_adjust(i,segment_start,(x,y),v,seg),feedback,PROFILE,seg,target)
   if lead and diagnostic['along_error']<=lead:break
   if abs(diagnostic['along_error'])<=tolerance:
    if seg.get('final_lateral'):lateral_fix(i,segment_start,(x,y),yaw if target is None else target,tolerance)
    break
   clear=collision.free_time(command);diagnostic['free_time']=clear
   if clear<PROFILE['collision']['handover']:
    for _ in range(4):pub.publish(Twist());time.sleep(.05)
    if target is not None:
     entry=dict(goal=i,mode='holonomic',status='fallback_to_pd',free_time=clear,seconds=round(time.monotonic()-started,2),measured=dict(latest))
     events.append(entry);print(json.dumps(entry),flush=True)
     turn(i,measured(),yaw)
     return pd_phase(i,x,y,yaw,segment_start,seg)
    entry=dict(goal=i,mode='direct_pd',status='handover_to_dwa',free_time=clear,seconds=round(time.monotonic()-started,2),measured=dict(latest))
    events.append(entry);print(json.dumps(entry),flush=True)
    phase(i,x,y,yaw,'move',segment_start=segment_start);return
   if clear<PROFILE['collision']['horizon']:command[0]*=clear/PROFILE['collision']['horizon']
   wl=PROFILE.get('wheel_limit')
   if wl:
    room=max(0.,wl['max']-wl['arm']*abs(command[2]));need=abs(command[0])+abs(command[1])
    if need>room and need>0:command[0]*=room/need;command[1]*=room/need
   msg=Twist();msg.linear.x,msg.linear.y,msg.angular.z=command;pub.publish(msg)
   latest['segment_guidance']=diagnostic
   sample=dict(t=time.time(),goal=i,mode=mode,**latest);samples.append(sample)
   if time.monotonic()-last_trace>=.2:trace_file.write(json.dumps(sample)+'\n');last_trace=time.monotonic()
   if time.monotonic()-started>70:raise RuntimeError('Goal timeout '+str(i))
   if rospy.is_shutdown():raise RuntimeError('ROS stopped')
   time.sleep(1./PROFILE['loop_hz'])
  if not lead:
   for _ in range(max(1,round(PROFILE['dwell_s']/.05))):pub.publish(Twist());time.sleep(.05)
  measured()
  entry=dict(goal=i,mode=mode,target=[x,y,yaw if target is None else target],status='corner_passed' if lead else 'direct_reached',planner_status=None,heading_reached=True,seconds=round(time.monotonic()-started,2),measured=dict(latest))
  events.append(entry);print(json.dumps(entry),flush=True)
 def turn_direct(i,yaw):
  if handle is not None and handle.get_comm_state()!=actionlib.CommState.DONE:
   handle.cancel()
   while handle.get_comm_state()!=actionlib.CommState.DONE:time.sleep(.05)
  s=PROFILE['direct_turn'];dt=1./s['hz'];started=time.monotonic();last_trace=0.
  print(json.dumps({'event':'phase_started','goal':i,'mode':'direct_turn','target':[None,None,yaw]}),flush=True)
  d0=turn_amount(measured()[2],yaw);way=math.copysign(1.,d0) if abs(d0)>math.pi/2 else 0.
  for attempt in range(3):
   w=0.
   while True:
    if time.time()-latest.get('feedback_at',0)>1.:feedback_wait();w=0.
    if time.time()-latest.get('imu_at',0)>.5:
     pub.publish(Twist());w=0.
     if time.monotonic()-started>20:raise RuntimeError('IMU lost during turn '+str(i))
     time.sleep(dt);continue
    v=measured();rate=yaw_rate()
    err=math.atan2(math.sin(yaw-v[2]),math.cos(yaw-v[2]))
    if way and abs(err)>math.pi/2 and err*way<0:err+=way*2*math.pi
    if abs(err)<=s['tolerance'] and abs(rate)<=s['settle_rate']:break
    ahead=err-s['lag']*rate
    if abs(ahead)>s['tolerance']:
     target=math.copysign(max(s['min'],min(s['max'],math.sqrt(2*s['brake']*abs(ahead)))),ahead)
    else:target=0.
    if target*w>0 and abs(target)>abs(w):w=math.copysign(min(abs(target),abs(w)+s['accel']*dt),target)
    elif target!=0 and target*w<=0:w=math.copysign(min(abs(target),max(s['min'],s['start'])),target)
    else:w=target
    msg=Twist();msg.angular.z=w;pub.publish(msg)
    sample=dict(t=time.time(),goal=i,mode='direct_turn',**latest);samples.append(sample)
    if time.monotonic()-last_trace>=.1:trace_file.write(json.dumps(sample)+'\n');last_trace=time.monotonic()
    if time.monotonic()-started>20:raise RuntimeError('Turn timeout '+str(i))
    if rospy.is_shutdown():raise RuntimeError('ROS stopped')
    time.sleep(dt)
   for _ in range(max(1,round(PROFILE['dwell_s']/.05))):pub.publish(Twist());time.sleep(.05)
   v=measured()
   if error(v[2],yaw)<=PROFILE['settled_yaw_tolerance']:break
  entry=dict(goal=i,mode='direct_turn',target=[v[0],v[1],yaw],status='direct_reached',planner_status=None,heading_reached=True,attempts=attempt+1,seconds=round(time.monotonic()-started,2),measured=dict(latest))
  events.append(entry);print(json.dumps(entry),flush=True)
  if error(v[2],yaw)>PROFILE['settled_yaw_tolerance']:raise RuntimeError('Turn not aligned after settling at '+str(i))
 def capture_photos(point,frames=None,label=None):
  import urllib.request
  c=PROFILE['capture'];started=time.monotonic()
  q=dict(line=c.get('line','A'),waypoint=point['index'],task=point['task'],frames=frames or c['frames'],spacing=c['spacing'],source='patrol')
  if label:q['label']=label
  body=json.dumps(q).encode()
  try:result=json.loads(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8780/api/capture',data=body,method='POST'),timeout=8).read())
  except Exception as e:result={'saved':[],'error':str(e)}
  print(json.dumps(dict(event='capture',goal=point['index'],saved=len(result['saved']),error=result.get('error',''),seconds=round(time.monotonic()-started,2))),flush=True)
 def turn(i,v,yaw):
  if PROFILE.get('direct_turn'):turn_direct(i,yaw)
  else:phase(i,v[0],v[1],yaw,'turn')
 def meter_aim(i,point,yaw):
  ma=PROFILE.get('meter_aim') or {}
  if not ma.get('enabled') or point.get('task')!=9:return
  import urllib.request
  total=0.
  try:
   import cv2
   if str(ROOT/'tools') not in sys.path:sys.path.insert(0,str(ROOT/'tools'))
   import meter_locate
   K=json.loads((ROOT/'config/camera_extrinsics.json').read_text())['intrinsics_color']['K']
   for attempt in range(ma.get('tries',2)):
    found=[];W=None
    for n in range(2):
     body=json.dumps(dict(line='M',waypoint=i,task=9,frames=1,spacing=0,label='meter_aim',source='patrol_meter_aim')).encode()
     cap=json.loads(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8780/api/capture',data=body,method='POST'),timeout=8).read())
     img=cv2.imread(str(ROOT/cap['dir']/cap['saved'][0]))
     if img is None:continue
     W=img.shape[1];d=meter_locate.locate(img)
     if d and .03<=d['r']/W<=.13:found.append(d)
    if len(found)<2 or abs(found[0]['cx']-found[1]['cx'])>.05*W:
     print(json.dumps(dict(event='meter_aim',goal=i,attempt=attempt,found=len(found),moved=round(total,3))),flush=True);break
    cx=(found[0]['cx']+found[1]['cx'])/2;r=(found[0]['r']+found[1]['r'])/2
    fx=K[0][0]*W/640.;cx0=K[0][2]*W/640.
    bearing=math.atan((cx-cx0)/fx);dist=ma.get('depth_m') or fx*ma.get('dial_radius_m',.065)/r
    lateral=dist*math.tan(bearing)
    room=ma.get('max_shift',.5)-abs(total)
    shift=max(-room,min(room,lateral))
    print(json.dumps(dict(event='meter_aim',goal=i,attempt=attempt,dial_x=round(cx/W,3),bearing_deg=round(math.degrees(bearing),1),
                          dist=round(dist,2),lateral=round(lateral,3),shift=round(shift,3),moved=round(total,3))),flush=True)
    if abs(lateral)<=ma.get('tol_m',.04) or abs(shift)<.02:break
    v=measured();tx,ty=v[0]+shift*math.sin(yaw),v[1]-shift*math.cos(yaw)
    seg=dict(PROFILE['pd_segments'].get(str(i),PROFILE.get('pd_default')) or {},speed=ma.get('speed',.15),xy_tolerance=.02,strafe=True)
    seg.pop('reverse',None);seg.pop('final_lateral',None)
    pd_phase(i,tx,ty,math.atan2(ty-v[1],tx-v[0]),(v[0],v[1]),seg,target=yaw)
    total+=shift
    v=measured()
    if error(v[2],yaw)>PROFILE['yaw_tolerance']:turn(i,v,yaw)
  except Exception as e:
   print(json.dumps(dict(event='meter_aim_error',goal=i,error=str(e))),flush=True)
 goals=json.loads((ROOT/PROFILE['route']).read_text(encoding='utf-8'))['waypoints']
 previous_xy=(0.,0.)
 rolling=False
 corners=PROFILE.get('corners') or {}
 def corner_here(k,point,seg):
  if not corners.get('enabled') or point.get('task',0) or point['index'] in corners.get('exclude',[]):return False
  if k+1>=len(goals) or k==0:return False
  nxt=goals[k+1];prv=goals[k-1]
  if math.hypot(nxt['x']-point['x'],nxt['y']-point['y'])<.05 or math.hypot(point['x']-prv['x'],point['y']-prv['y'])<.05:return False
  nseg=PROFILE['pd_segments'].get(str(nxt['index']),PROFILE.get('pd_default'))
  if nseg is None or nseg.get('reverse') or seg is None or seg.get('reverse'):return False
  a=math.atan2(point['y']-prv['y'],point['x']-prv['x']);b=math.atan2(nxt['y']-point['y'],nxt['x']-point['x'])
  return error(a,b)<=math.radians(corners.get('max_turn_deg',100))
 def strafe_views(i,point,views,yaw,sv):
  seg=dict(PROFILE['pd_segments'].get(str(i),PROFILE.get('pd_default')) or {},speed=sv.get('speed',.15))
  for n,(vx_,vy_) in enumerate(views[1:],1):
   start=views[n-1];travel=math.atan2(vy_-start[1],vx_-start[0])
   pd_phase(i,vx_,vy_,travel,start,seg,target=yaw)
   v=measured()
   if error(v[2],yaw)>PROFILE['yaw_tolerance']:turn(i,v,yaw)
   print(json.dumps(dict(event='strafe_view',goal=i,view=n,measured=dict(latest))),flush=True)
   if point.get('task',0) and CAPTURE:capture_photos(point)
   vision_job(point)
 VIS={'proc':None,'results':[],'n':0,'out':None}
 def vision_start(preload=None):
  vc=PROFILE.get('vision') or {}
  if not vc.get('enabled'):return
  import threading
  venv=os.environ.copy()
  if preload:venv['VISION_PRELOAD']=preload
  proc=subprocess.Popen(['/usr/bin/python3','-u',str(ROOT/'tools/vision_worker.py')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
   stderr=open(ROOT/'logs/vision_worker.log','a'),text=True,start_new_session=True,env=venv)
  VIS['proc']=proc
  def reader():
   for line in proc.stdout:
    try:d=json.loads(line)
    except ValueError:continue
    if d.get('event')=='vision_ready' and d.get('out_dir'):VIS['out']=d['out_dir']
    VIS['results'].append(d);print(json.dumps(d,ensure_ascii=False),flush=True)
  threading.Thread(target=reader,daemon=True).start()
 def vision_alive():
  if VIS['proc'] is not None and VIS['proc'].poll() is not None:
   old=VIS['out'];print(json.dumps(dict(event='vision_restarted',exit=VIS['proc'].returncode,preload=old)),flush=True)
   if old and old not in VIS['outs']:VIS['outs'].append(old)
   VIS['out']=None
   vision_start(preload=os.pathsep.join(os.path.join(d,'results.jsonl') for d in VIS['outs']) or None)
 def vision_job(point):
  vc=PROFILE.get('vision') or {}
  vision_alive()
  if VIS['proc'] is None or point.get('task') not in vc.get('tasks',[1]):return
  if RESUME and point['index'] in (RESUME.get('vision_sent') or []):
   print(json.dumps(dict(event='vision_skipped_resume',goal=point['index'])),flush=True);return
  import urllib.request
  try:
   nf=max(1,int(vc.get('frames',1)))
   body=json.dumps(dict(line=vc.get('line','V'),waypoint=point['index'],task=point['task'],frames=nf,spacing=.07 if nf>1 else 0,label='vision',source='patrol_vision')).encode()
   cap=json.loads(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8780/api/capture',data=body,method='POST'),timeout=8).read())
   if len(cap['saved'])>1:
    import cv2
    def sharp(n):
     g=cv2.imread(str(ROOT/cap['dir']/n),cv2.IMREAD_GRAYSCALE)
     return cv2.Laplacian(g,cv2.CV_64F).var() if g is not None else -1
    cap['saved']=[max(cap['saved'],key=sharp)]
   VIS['n']+=1;VIS['last_image']=str(ROOT/cap['dir']/cap['saved'][0])
   line='B' if 'national_b' in PROFILE['route'] else 'A'
   VIS['proc'].stdin.write(json.dumps(dict(id=VIS['n'],task=point['task'],image=str(ROOT/cap['dir']/cap['saved'][0]),line=line,goal=point['index'],view=VIS.get('view',0),views=VIS.get('views',1)))+'\n');VIS['proc'].stdin.flush()
   VIS['sent'].add(point['index'])
  except Exception as e:print(json.dumps(dict(event='vision_capture_error',goal=point['index'],error=str(e))),flush=True)
 QC={}
 def people_check(path):
  qc=PROFILE.get('quick_check') or {}
  import cv2,numpy as np
  if 'sess' not in QC:
   import onnxruntime as ort
   QC['sess']=ort.InferenceSession(str(ROOT/qc.get('model','models/people_v1.onnx')),providers=['CPUExecutionProvider'])
   QC['K']=json.loads((ROOT/'config/camera_extrinsics.json').read_text())['intrinsics_color']['K']
  img=cv2.imread(path)
  if img is None:return 0,dict(error='no image')
  H,W=img.shape[:2];S=640;r=min(S/W,S/H);nw,nh=int(round(W*r)),int(round(H*r))
  pad=np.full((S,S,3),114,np.uint8);top,left=(S-nh)//2,(S-nw)//2
  pad[top:top+nh,left:left+nw]=cv2.resize(img,(nw,nh))
  x=pad[:,:,::-1].transpose(2,0,1)[None].astype(np.float32)/255.
  sess=QC['sess'];out=sess.run(None,{sess.get_inputs()[0].name:x})[0][0]
  if out.shape[0]>out.shape[1]:out=out.T
  sc=out[4:].max(0);keep=sc>=qc.get('conf',.5)
  bx=[];cf=[]
  for (cx,cy,w,h),c in zip(out[:4,keep].T,sc[keep]):
   x1=(cx-w/2-left)/r;y1=(cy-h/2-top)/r;bx.append([float(x1),float(y1),float(w/r),float(h/r)]);cf.append(float(c))
  idx=cv2.dnn.NMSBoxes(bx,cf,qc.get('conf',.5),.5) if bx else []
  boxes=[bx[i] for i in np.array(idx).flatten()] if len(idx) else []
  boxes=[b for b in boxes if b[3]>=qc.get('min_h',.12)*H]
  if not boxes:return 0,dict(n=0)
  mh=max(b[3] for b in boxes);front=[b for b in boxes if b[3]>=qc.get('front_h',.75)*mh]
  lm=min(b[0] for b in front);rm=W-max(b[0]+b[2] for b in front)
  thr=qc.get('cramped',.12)*W;edge=.01*W;fx=QC['K'][0][0]*W/640.
  info=dict(n=len(front),left=round(lm),right=round(rm))
  d=0.
  if (lm<edge or lm<thr) and rm>2*lm+.05*W:d=math.degrees(math.atan((rm-lm)/2./fx))
  elif (rm<edge or rm<thr) and lm>2*rm+.05*W:d=-math.degrees(math.atan((lm-rm)/2./fx))
  if d:d=math.copysign(min(qc.get('max_deg',15),max(qc.get('min_deg',6),abs(d))),d)
  return round(d,1),info
 def quick_check(i,point,yaw):
  qc=PROFILE.get('quick_check') or {}
  if not qc.get('enabled') or point.get('task')!=1 or not VIS.get('last_image') or VIS['proc'] is None:return
  t0=time.monotonic()
  try:d,info=people_check(VIS['last_image'])
  except Exception as e:print(json.dumps(dict(event='quick_check_error',goal=i,error=str(e))),flush=True);return
  print(json.dumps(dict(event='quick_check',goal=i,turn_deg=d,seconds=round(time.monotonic()-t0,2),**info)),flush=True)
  if not d:return
  turn(i,measured(),yaw+math.radians(d))
  VIS['view']=1;VIS['views']=2;vision_job(point);VIS['view']=0;VIS['views']=1
  turn(i,measured(),yaw)
  print(json.dumps(dict(event='quick_check_reshot',goal=i,turn_deg=d,seconds=round(time.monotonic()-t0,2))),flush=True)
 def vision_finish():
  if VIS['proc'] is None:return
  vision_alive()
  try:
   VIS['proc'].stdin.write('{"cmd":"report"}\n');VIS['proc'].stdin.flush()
   t=time.time()
   while time.time()-t<35 and not any(d.get('event')=='vision_report' for d in VIS['results']):time.sleep(.2)
   rep=[d for d in VIS['results'] if d.get('event')=='vision_report']
   if rep:
    summary['vision']=rep[-1]
    for l in rep[-1]['lines']:print('播报：'+l,flush=True)
   else:summary['vision_error']='no vision_report'
   VIS['proc'].stdin.write('{"cmd":"quit"}\n');VIS['proc'].stdin.flush();VIS['proc'].wait(5)
  except Exception as e:summary['vision_error']=str(e)
 BAG={'proc':None,'path':None}
 LANE_SAMPLES=open(ROOT/('logs/lane_samples_'+PROFILE_NAME+'.jsonl'),'a' if RESUME else 'w',buffering=1)
 def bag_start():
  if not PROFILE.get('record_bag'):return
  (ROOT/'logs/bags').mkdir(parents=True,exist_ok=True)
  BAG['path']=str(ROOT/'logs/bags'/(PROFILE_NAME+'_'+time.strftime('%Y%m%d_%H%M%S')+'.bag'))
  BAG['proc']=subprocess.Popen(['rosbag','record','-O',BAG['path'],'/scan','/odom','/odom_raw','/vel_raw','/wit/imu','/tf','/tf_static',
   '/amcl_pose','/initialpose','/cmd_vel'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
  summary['bag']=BAG['path'];(ROOT/'run/patrol_bag.pid').write_text(str(BAG['proc'].pid))
 def bag_stop():
  if BAG['proc'] is not None and BAG['proc'].poll() is None:
   import signal as _s
   os.killpg(BAG['proc'].pid,_s.SIGINT)
   try:BAG['proc'].wait(10)
   except Exception:pass
 LANE_KEEP={'res':{},'stop':False,'corr':0.,'seg':None,'last':0.,'log':{}}
 HALF_BODY=.141
 def lane_poll():
  import urllib.request
  while not LANE_KEEP['stop']:
   try:LANE_KEEP['res']=json.loads(urllib.request.urlopen('http://127.0.0.1:8780/api/lane',timeout=1).read())
   except Exception:pass
   time.sleep(.06)
 LANE_OFFS={}
 try:LANE_OFFS=json.loads((ROOT/'config/lane_offsets.json').read_text())
 except (OSError,ValueError):pass
 def lane_start():
  lk=PROFILE.get('lane_keep') or {}
  if lk.get('enabled'):
   import threading;threading.Thread(target=lane_poll,daemon=True).start()
 def lane_adjust(i,start,end,v,seg):
  lk=PROFILE.get('lane_keep') or {}
  if not lk.get('enabled') or seg.get('reverse'):return v
  key=(i,round(start[0],3),round(start[1],3))
  if LANE_KEEP['seg']!=key:
   okey='%s,%s,%s,%s'%(round(start[0],2),round(start[1],2),round(end[0],2),round(end[1],2))
   c0=LANE_OFFS.get(okey,{}).get('offset',0.) if lk.get('learned') else 0.
   LANE_KEEP.update(seg=key,corr=max(-lk.get('max',.10),min(lk.get('max',.10),c0)),last=time.time(),c0=c0)
  dx,dy=end[0]-start[0],end[1]-start[1];L=math.hypot(dx,dy)
  if L<.3:return v
  ux,uy=dx/L,dy/L;nx,ny=-uy,ux
  al=(v[0]-start[0])*ux+(v[1]-start[1])*uy
  amcl=(v[0]-start[0])*nx+(v[1]-start[1])*ny
  head=math.atan2(math.sin(v[2]-math.atan2(uy,ux)),math.cos(v[2]-math.atan2(uy,ux)))
  r=LANE_KEEP['res'];now=time.time();dt=min(.2,now-LANE_KEEP['last']);LANE_KEEP['last']=now
  if ('center' in r and now-r.get('t',0)<.35 and abs(head)<math.radians(12) and .05<al<L-.25
      and .5<r.get('width',0)<.7):
   lane_left=-r['center']*math.cos(head)
   if abs((lane_left-amcl)-LANE_KEEP.get('c0',0.))>lk.get('gate',.08):
    LANE_KEEP['rejected']=LANE_KEEP.get('rejected',0)+1
    return v if not lk.get('apply',True) else [v[0]+LANE_KEEP['corr']*nx,v[1]+LANE_KEEP['corr']*ny,v[2]]
   LANE_SAMPLES.write(json.dumps(dict(t=r['t'],now=now,goal=i,start=list(start),end=list(end),lane_left=lane_left,amcl_left=amcl,head=head,width=r['width'],pose=list(v)))+'\n')
   a=min(1.,dt/lk.get('tau',.4))
   LANE_KEEP['corr']+=a*((lane_left-amcl)-LANE_KEEP['corr'])
   m=lk.get('max',.10);LANE_KEEP['corr']=max(-m,min(m,LANE_KEEP['corr']))
   clear=r['width']/2-abs(lane_left)-HALF_BODY
   g=LANE_KEEP['log'].setdefault(i,dict(n=0,min_clear=9.,max_off=0.,corr=[]))
   g['n']+=1;g['min_clear']=min(g['min_clear'],clear);g['max_off']=max(g['max_off'],abs(lane_left))
   g['corr'].append(LANE_KEEP['corr'])
  if not lk.get('apply',True):return v
  k=LANE_KEEP['corr']
  return [v[0]+k*nx,v[1]+k*ny,v[2]]
 def lane_finish():
  out={}
  for g,d in LANE_KEEP['log'].items():
   out[g]=dict(frames=d['n'],min_clear_cm=round(100*d['min_clear'],1),max_off_cm=round(100*d['max_off'],1),
               corr_cm=round(100*sum(d['corr'])/len(d['corr']),1))
  LANE_KEEP['stop']=True
  if out:
   summary['lane_check']=out
   bad=[g for g,d in out.items() if d['min_clear_cm']<3]
   print(json.dumps(dict(event='lane_check',segments=out,close_to_line=bad)),flush=True)
 def sign_look(goal,tag):
  import urllib.request
  started=time.monotonic();res={'route':None}
  try:
   body=json.dumps(dict(line='S',waypoint=goal,task=7,frames=1,spacing=0,label='sign_'+tag,source='patrol_sign')).encode()
   cap=json.loads(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8780/api/capture',data=body,method='POST'),timeout=8).read())
   img=str(ROOT/cap['dir']/cap['saved'][0])
   dbg=str(ROOT/'logs'/('sign_'+tag+'_'+time.strftime('%H%M%S')+'.jpg'))
   got=sign_ask(img,dbg)
   if got is None:
    out=subprocess.run(['/usr/bin/python3',str(ROOT/'tools/sign_route.py'),img,'--debug',dbg],capture_output=True,text=True,timeout=25)
    got=json.loads(out.stdout.strip().splitlines()[-1]);got['warm']=False
   res=dict(got);res['image']=dbg if os.path.exists(dbg) else img
  except Exception as e:res['error']=str(e)
  res.update(event='sign_look',look=tag,goal=goal,seconds=round(time.monotonic()-started,2))
  print(json.dumps(res,ensure_ascii=False),flush=True)
  return res
 SIGN={'proc':None,'ready':False,'lock':threading.Lock()}
 def sign_start():
  if not PROFILE.get('sign_branch'):return
  try:
   SIGN['proc']=subprocess.Popen(['/usr/bin/python3','-u',str(ROOT/'tools/sign_route.py'),'--serve'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
    stderr=open(ROOT/'logs/sign_serve.log','w'),text=True,start_new_session=True)
  except Exception as e:print(json.dumps(dict(event='sign_serve_error',error=str(e))),flush=True)
 def sign_ask(img,dbg):
  with SIGN['lock']:return sign_ask_locked(img,dbg)
 def sign_ask_locked(img,dbg):
  p=SIGN['proc']
  if p is None or p.poll() is not None:return None
  try:
   if not SIGN['ready']:
    import select
    r,_,_=select.select([p.stdout],[],[],15)
    if not r:return None
    SIGN['ready']=json.loads(p.stdout.readline()).get('ready',False)
   p.stdin.write(json.dumps(dict(image=img,debug=dbg))+'\n');p.stdin.flush()
   import select
   r,_,_=select.select([p.stdout],[],[],10)
   if not r:return None
   res=json.loads(p.stdout.readline());res['warm']=True;return res
  except Exception as e:
   print(json.dumps(dict(event='sign_serve_error',error=str(e))),flush=True);return None
 def sign_stop():
  p=SIGN['proc']
  if p is not None and p.poll() is None:
   try:p.stdin.close();p.wait(3)
   except Exception:
    try:p.kill()
    except Exception:pass
 TL={'proc':None,'ready':False}
 def traffic_start():
  if not (PROFILE.get('traffic_light') or {}).get('enabled'):return
  try:
   TL['proc']=subprocess.Popen(['/usr/bin/python3','-u',str(ROOT/'tools/traffic_light.py'),'--serve'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
    stderr=open(ROOT/'logs/traffic_serve.log','w'),text=True,start_new_session=True)
  except Exception as e:print(json.dumps(dict(event='traffic_serve_error',error=str(e))),flush=True)
 def traffic_ask(img,out):
  p=TL['proc']
  if p is None or p.poll() is not None:return None
  import select
  try:
   if not TL['ready']:
    r,_,_=select.select([p.stdout],[],[],20)
    if not r:return None
    TL['ready']=json.loads(p.stdout.readline()).get('ready',False)
   p.stdin.write(json.dumps(dict(image=img,out=out))+'\n');p.stdin.flush()
   r,_,_=select.select([p.stdout],[],[],8)
   if not r:return None
   return json.loads(p.stdout.readline())
  except Exception as e:
   print(json.dumps(dict(event='traffic_serve_error',error=str(e))),flush=True);return None
 def traffic_stop():
  p=TL['proc']
  if p is not None and p.poll() is None:
   try:p.stdin.close();p.wait(3)
   except Exception:
    try:p.kill()
    except Exception:pass
 def ir_shot(i,point):
  if point.get('task')!=8 or not (PROFILE.get('ir_shot') or {}).get('enabled'):return
  import urllib.request
  t0=time.monotonic();res={}
  for n in range(2):
   try:
    body=json.dumps(dict(label='D楼红外_g%d'%i)).encode()
    res=json.loads(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8780/api/ir/shot',data=body,method='POST'),timeout=6).read())
    if res.get('ok'):break
   except Exception as e:res=dict(ok=False,error=str(e))
   time.sleep(.3)
  ev=dict(event='ir_shot',goal=i,ok=bool(res.get('ok')),file=res.get('file'),error=res.get('error'),seconds=round(time.monotonic()-t0,2))
  print(json.dumps(ev,ensure_ascii=False),flush=True);summary.setdefault('ir',[]).append(ev)
  if ev['ok'] and ev.get('file'):
   vision_alive()
   if VIS['proc'] is not None:
    try:
     VIS['n']+=1;line='B' if 'national_b' in PROFILE['route'] else 'A'
     VIS['proc'].stdin.write(json.dumps(dict(id=VIS['n'],task=8,image=str(ROOT/'dataset'/ev['file']),line=line,goal=i,view=0,views=1))+'\n');VIS['proc'].stdin.flush()
     VIS['sent'].add(i)
    except Exception as e:print(json.dumps(dict(event='vision_ir_error',goal=i,error=str(e))),flush=True)
 def traffic_wait(i,point):
  tc=PROFILE.get('traffic_light') or {}
  if not tc.get('enabled') or point.get('task')!=6:return
  import urllib.request
  t0=time.monotonic();seq=[];greens=0;n=0;why='';res={}
  outdir=VIS.get('out') or str(ROOT/'logs/traffic')
  while True:
   n+=1
   try:
    body=json.dumps(dict(line='T',waypoint=i,task=6,frames=1,spacing=0,label='traffic',source='patrol_traffic')).encode()
    cap=json.loads(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8780/api/capture',data=body,method='POST'),timeout=8).read())
    img=str(ROOT/cap['dir']/cap['saved'][0])
    res=traffic_ask(img,os.path.join(outdir,'g%02d_traffic_%s.jpg'%(i,'first' if n==1 else 'last'))) or dict(state='unknown',error='no answer')
   except Exception as e:res=dict(state='nocam',error=str(e))
   st=res.get('state','unknown');el=time.monotonic()-t0
   if not seq or seq[-1][0]!=st:seq.append([st,round(el,1)])
   print(json.dumps(dict(event='traffic_look',goal=i,n=n,state=st,conf=res.get('conf'),t=round(el,1),error=res.get('error'))),flush=True)
   if st=='G':
    greens+=1
    if greens>=tc.get('green_frames',2) or res.get('conf',0)>=tc.get('green_sure',0.7):why='green';break
   else:greens=0
   if st=='unknown' and all(s[0]=='unknown' for s in seq) and el>=tc.get('unknown_go_s',5):why='no_light_seen';break
   if st=='nocam' and all(s[0]=='nocam' for s in seq) and el>=tc.get('nocam_go_s',20):why='camera_failed';break
   if el>=tc.get('max_wait_s',60):why='timeout';break
   time.sleep(tc.get('period_s',0.15))
  ev=dict(event='traffic_light',goal=i,decision=why,waited_s=round(time.monotonic()-t0,1),looks=n,states=seq)
  print(json.dumps(ev),flush=True);summary.setdefault('traffic',[]).append(ev)
 early={}
 def sign_early(i):
  sb=PROFILE.get('sign_branch') or {}
  if not sb or early or i!=sb.get('early_goal',4):return
  import threading
  early['started']=time.monotonic()
  def work():early['res']=sign_look(i,'early')
  early['thread']=threading.Thread(target=work,daemon=True);early['thread'].start()
 def sign_branch(k,point):
  sb=PROFILE.get('sign_branch') or {}
  if not sb or point.get('task')!=7:return
  res=None
  if early.get('thread'):
   early['thread'].join(timeout=sb.get('early_wait',4))
   r=early.get('res')
   if r and r.get('sign') and r.get('route') in ('A','B'):res=dict(r,used='early')
  if res is None:res=dict(sign_look(point['index'],'stop'),used='stop')
  rd=sb.get('retry_deg')
  if rd and not res.get('sign'):
   for d in (rd,-rd):
    turn(point['index'],measured(),point['yaw']+math.radians(d))
    r=sign_look(point['index'],'retry%+d'%d)
    if r.get('sign'):res=dict(r,used='retry%+d'%d);break
   turn(point['index'],measured(),point['yaw'])
  res.update(event='sign_route',goal=point['index'],mode=sb.get('mode','log'))
  print(json.dumps(res,ensure_ascii=False),flush=True);summary['sign']=res
  if early.get('res'):summary['sign_early']=early['res']
  if res.get('text'):print('播报：'+res['text'],flush=True)
  if res.get('report'):
   try:subprocess.Popen(['/usr/bin/python3',str(ROOT/'tools/referee.py'),'report','sign',res['report'],'--sub','禁止通行'] +
                        ([res['image']] if res.get('image') else []),stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
   except Exception as e:print(json.dumps(dict(event='referee_error',error=str(e))),flush=True)
  want=res.get('route')
  if sb.get('mode')!='auto' or want not in ('A','B'):return
  other=json.loads((ROOT/'profiles'/(sb['profiles'][want]+'.json')).read_text())
  if other['route']==PROFILE['route']:return
  new=json.loads((ROOT/other['route']).read_text(encoding='utf-8'))['waypoints']
  if len(new)<=k or any(math.hypot(a['x']-b['x'],a['y']-b['y'])>.02 for a,b in zip(new[:k+1],goals[:k+1])):
   print(json.dumps(dict(event='sign_route_rejected',reason='routes differ before the branch')),flush=True);return
  goals[k+1:]=new[k+1:]
  PROFILE['pd_segments']=other['pd_segments'];PROFILE['route']=other['route'];summary['route']=other['route']
  corners.clear();corners.update(other.get('corners') or {})
  for key in ('turn_views','strafe_views'):PROFILE[key]=other.get(key) or {}
  summary['switched_profile']=sb['profiles'][want]
  print(json.dumps(dict(event='sign_route_switched',to=want,route=other['route'],remaining=len(goals)-k-1)),flush=True)
 VIS['outs']=[]; VIS['sent']=set()
 def save_progress(next_k):
  PROGRESS.write_text(json.dumps(dict(next_k=next_k,previous_xy=list(previous_xy),goals=goals,route=PROFILE['route'],
   pd_segments=PROFILE['pd_segments'],corners=corners,turn_views=PROFILE.get('turn_views') or {},
   strafe_views=PROFILE.get('strafe_views') or {},vision_outs=VIS['outs']+([VIS['out']] if VIS['out'] and VIS['out'] not in VIS['outs'] else []),
   vision_sent=sorted(VIS['sent']),attempt=(RESUME or {}).get('attempt',-1)+1 if RESUME else 0,
   amcl_original=summary.get('amcl_original'),sign=summary.get('sign'),switched_profile=summary.get('switched_profile'),
   t=time.time()),ensure_ascii=False))
 start_k=0
 if RESUME:
  goals[:]=RESUME['goals'];previous_xy=tuple(RESUME['previous_xy']);start_k=RESUME['next_k']
  PROFILE['route']=summary['route']=RESUME['route'];PROFILE['pd_segments']=RESUME['pd_segments']
  corners.clear();corners.update(RESUME.get('corners') or {})
  PROFILE['turn_views']=RESUME.get('turn_views') or {};PROFILE['strafe_views']=RESUME.get('strafe_views') or {}
  if RESUME.get('sign'):summary['sign']=RESUME['sign'];early['done']=True
  if RESUME.get('switched_profile'):summary['switched_profile']=RESUME['switched_profile']
  VIS['outs']=list(RESUME.get('vision_outs') or []);VIS['sent']=set(RESUME.get('vision_sent') or [])
  summary['completed_goals']=[g['index'] for g in goals[:start_k]]
 vision_start(preload=os.pathsep.join(os.path.join(d,'results.jsonl') for d in VIS['outs']) or None)
 if not summary.get('sign'):sign_start()
 traffic_start()
 lane_start()
 bag_start()
 save_progress(start_k)
 for k,point in enumerate(goals):
  if k<start_k:continue
  i=point['index'];x,y,yaw=point['x'],point['y'],point['yaw'];v=measured()
  print(json.dumps({'event':'logical_goal_started','goal':i,'of':len(goals),'name':point['name']}),flush=True)
  sv=(PROFILE.get('strafe_views') or {}).get(str(i));views=None
  if sv:
   lx,ly=-math.sin(yaw),math.cos(yaw)
   views=[(x+o*lx,y+o*ly) for o in sv['offsets']];x,y=views[0]
  ndx,ndy=x-previous_xy[0],y-previous_xy[1]
  passed_corner=False;arrived_holo=False;strafed=False
  if math.hypot(ndx,ndy)>1e-6 and math.hypot(x-v[0],y-v[1])>.05:
   bearing=math.atan2(ndy,ndx) if math.hypot(ndx,ndy)>.01 else math.atan2(y-v[1],x-v[0])
   seg=PROFILE['pd_segments'].get(str(i),PROFILE.get('pd_default'))
   drive=bearing+math.pi if seg and seg.get('reverse') else bearing
   hc=PROFILE.get('holonomic',{})
   if seg is not None and hc.get('enabled') and seg.get('holonomic',True):
    sg=hc.get('strafe_goals')
    if hc.get('strafe') and (i in sg if sg else True) and math.hypot(ndx,ndy)<=hc.get('strafe_max_len',1.0) and not seg.get('reverse'):
     held=round(v[2]/(math.pi/2))*(math.pi/2)
     pd_phase(i,x,y,drive,previous_xy,dict(seg,strafe=True),target=held);strafed=True
    else:
     pd_phase(i,x,y,drive,previous_xy,seg,target=yaw);arrived_holo=True
   elif seg is not None:
    if not rolling and error(v[2],drive)>.06:turn(i,v,drive)
    sign_early(i)
    if corner_here(k,point,seg):
     pd_phase(i,x,y,drive,previous_xy,dict(seg,exit_speed=corners['exit_speed'],finish_lead=corners['lead']),rolling=rolling)
     passed_corner=True
    else:pd_phase(i,x,y,drive,previous_xy,seg,rolling=rolling)
   else:phase(i,x,y,bearing,'move',segment_start=previous_xy)
  rolling=passed_corner
  v=measured()
  arrive_tol=PROFILE.get('arrive_yaw_tolerance',PROFILE['yaw_tolerance']) if arrived_holo else PROFILE['yaw_tolerance']
  if strafed and not point.get('task',0) and k+1<len(goals) and goals[k+1]['index']!=PROFILE.get('garage_goal_index'):pass
  elif not passed_corner and error(v[2],yaw)>arrive_tol:turn(i,v,yaw)
  meter_aim(i,point,yaw)
  if point.get('task',0) and CAPTURE:
   capture_photos(point)
   ex=(PROFILE.get('capture') or {}).get('extra_yaw_deg',[])
   for d in ex:
    turn(i,measured(),yaw+math.radians(d));capture_photos(point,frames=3,label='yaw%+d'%d)
   if ex:turn(i,measured(),yaw)
  ir_shot(i,point)
  traffic_wait(i,point)
  sign_branch(k,point)
  _tv=(PROFILE.get('turn_views') or {}).get(str(i))
  VIS['view']=0;VIS['views']=1+len(_tv['yaw_deg']) if _tv else 1
  vision_job(point)
  if not _tv:quick_check(i,point,yaw)
  tv=(PROFILE.get('turn_views') or {}).get(str(i))
  if tv:
   for n,d in enumerate(tv.get('yaw_deg',[])):
    turn(i,measured(),yaw+math.radians(d))
    print(json.dumps(dict(event='turn_view',goal=i,deg=d,measured=dict(latest))),flush=True)
    VIS['view']=n+1;VIS['views']=1+len(tv['yaw_deg']);vision_job(point)
   VIS['view']=0;VIS['views']=1
   if not tv.get('stay'):turn(i,measured(),yaw)
  if views:
   strafe_views(i,point,views,yaw,sv);x,y=views[-1]
  previous_xy=(x,y)
  summary['completed_goals'].append(i)
  print(json.dumps({'event':'logical_goal_completed','goal':i,'of':len(goals),'measured':dict(latest)}),flush=True)
  save_progress(k+1)
 lane_finish()
 vision_finish()
 summary['completed']=True
except BaseException as e:
 summary['error']=str(e) or type(e).__name__;print('Stopped: '+summary['error'],flush=True)
 summary['interrupted']=isinstance(e,KeyboardInterrupt)
finally:
 if handle is not None:handle.cancel()
 for _ in range(15):pub.publish(Twist());time.sleep(.05)
 try:sign_stop()
 except Exception:pass
 try:traffic_stop()
 except Exception:pass
 try:bag_stop()
 except Exception:pass
 if writer is not None:
  writer.terminate()
  try:writer.wait(timeout=4)
  except subprocess.TimeoutExpired:writer.kill()
 may_resume=os.environ.get('RC_SUPERVISED')=='1' and not summary.get('completed') and not summary.get('interrupted')
 summary['may_resume']=may_resume
 if summary.get('amcl_original') and not may_resume:
  try:Client('/amcl',timeout=5).update_configuration(summary['amcl_original'])
  except Exception as e:summary['amcl_restore_error']=str(e)
 if config is not None and original is not None:
  try:config.update_configuration(original);summary['dwa_restored']=True
  except Exception as e:summary['restore_error']=str(e)
 trace_file.close()
 summary['final']=dict(latest);summary['finished_at']=time.time()
 (ROOT/('run/patrol_'+PROFILE_NAME+'_result.json')).write_text(json.dumps(summary,indent=2))
 (ROOT/('run/patrol_'+PROFILE_NAME+'_trace.json')).write_text(json.dumps(samples))
 print(json.dumps(summary),flush=True)
 for sub in subs:sub.unregister()
 rospy.signal_shutdown('Corner trial ended')

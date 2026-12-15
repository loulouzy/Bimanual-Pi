"""Remote supervisor for this project's read-only ROS subscriber only.

The SDK container's PID 1 already has its configured ROS environment. Reuse
that environment rather than sourcing every overlay on each reconnect.
EOF or an expired heartbeat kills only the subscriber's private process group.
"""
RUNNER = r'''import ctypes,json,os,signal,subprocess,sys,threading,time
diagnostics=sys.stderr if len(sys.argv)>4 and sys.argv[4]=='binary' else sys.stdout
def stage(value):print(json.dumps(dict(startup_stage=value)),file=diagnostics,flush=True)
stage('preparing_sdk_environment')
keys={'PATH','PYTHONPATH','LD_LIBRARY_PATH','AMENT_PREFIX_PATH','RMW_IMPLEMENTATION',
      'ROS_DOMAIN_ID','ROS_DISTRO','ROS_VERSION','ROS_PYTHON_VERSION','ROS_LOCALHOST_ONLY',
      'ROS_AUTOMATIC_DISCOVERY_RANGE','ROS_STATIC_PEERS','CYCLONEDDS_URI',
      'FASTRTPS_DEFAULT_PROFILES_FILE','FASTDDS_DEFAULT_PROFILES_FILE'}
env=os.environ.copy()
environment_path=sys.argv[3] if len(sys.argv)>3 else '/proc/1/environ'
raw=dict(x.split(b'=',1) for x in open(environment_path,'rb').read().split(b'\0') if b'=' in x)
for key in keys:
 if key.encode() in raw:env[key]=raw[key.encode()].decode()
if not env.get('PYTHONPATH') or not env.get('LD_LIBRARY_PATH'):
 raise RuntimeError('SDK container has no initialized ROS environment')
stage('starting_readonly_subscriber')
supervisor_pid=os.getpid()
def parent_lifetime():
 if ctypes.CDLL(None).prctl(1,signal.SIGTERM)!=0:os._exit(125)
 if os.getppid()!=supervisor_pid:os._exit(0)
child=subprocess.Popen([sys.executable,'-u','-c',sys.argv[1],sys.argv[2]],
                       env=env,stdin=subprocess.DEVNULL,start_new_session=True,preexec_fn=parent_lifetime)
eof=threading.Event();last=[time.monotonic()]
def lease():
 try:
  for line in sys.stdin:
   if line.strip()=='alive':last[0]=time.monotonic()
 finally:eof.set()
threading.Thread(target=lease,daemon=True).start()
try:
 while child.poll() is None:
  if eof.wait(.1) or time.monotonic()-last[0]>5:break
finally:
 if child.poll() is None:
  try:os.killpg(child.pid,signal.SIGTERM)
  except ProcessLookupError:pass
  try:child.wait(timeout=2)
  except subprocess.TimeoutExpired:
   try:os.killpg(child.pid,signal.SIGKILL)
   except ProcessLookupError:pass
   child.wait()
sys.exit(child.returncode)
'''

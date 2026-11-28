"""Guest-side programs, run as ``python3 -I -c`` through workspace stdio.

The supervisor reads one JSON spec line, then host frames on stdin
(``D<b64>`` data, ``E`` end of input, ``K<signal>`` signal the command's
process group) and writes frames on stdout (``S<pid>``, ``O<b64>``, ``E<b64>``,
``C`` input closed, ``X<json>`` final status, ``F<message>`` start failure).
Losing the control channel kills the command's process group.
"""

from __future__ import annotations

SUPERVISOR = r"""
import base64,fnmatch,json,os,queue,signal,subprocess,sys,threading
out=sys.stdout.buffer;lock=threading.Lock()
def emit(tag,data=b""):
 with lock:out.write(tag+data+b"\n");out.flush()
control=sys.stdin.buffer
spec=json.loads(control.readline())
STRIP={"CODEX_EXEC_SERVER_NOISE_AUTH_TOKEN","NODE_REPL_AUTH_TOKEN","OPENAI_FEDERATION_RULE_ID","OPENAI_IDENTITY_TOKEN_FILE","OPENAI_WORKLOAD_IDENTITY_CONTEXT"}
CORE={"PATH","SHELL","TMPDIR","TEMP","TMP","HOME","LANG","LC_ALL","LC_CTYPE","LOGNAME","USER"}
def match(name,patterns):return any(fnmatch.fnmatchcase(name.lower(),p.lower()) for p in patterns)
def environment():
 policy=spec.get("policy")
 if spec.get("inheritDefaults"):env=dict(os.environ)
 elif policy is None:env={}
 else:
  inherit=policy.get("inherit","all")
  env={} if inherit=="none" else {k:v for k,v in os.environ.items() if inherit=="all" or k in CORE}
  if not policy.get("ignoreDefaultExcludes"):
   preserved=set(spec.get("preservedEnv") or ())
   env={k:v for k,v in env.items() if k in preserved or (isinstance(v,str) and v.startswith("koder-secret-v1.")) or not any(w in k.lower() for w in("key","secret","token"))}
  env={k:v for k,v in env.items() if not match(k,policy.get("exclude",[]))}
  env.update(policy.get("set") or {})
  if policy.get("includeOnly"):env={k:v for k,v in env.items() if match(k,policy["includeOnly"])}
 env.update(spec.get("env") or {})
 for name in STRIP:env.pop(name,None)
 return env
argv=spec["argv"];arg0=spec.get("arg0")
try:
 child=subprocess.Popen([arg0 or argv[0],*argv[1:]],executable=argv[0],cwd=spec["cwd"],env=environment(),
  stdin=subprocess.PIPE if spec.get("stdin") else subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
  start_new_session=True)
except Exception as error:
 emit(b"F",type(error).__name__.encode());sys.exit(0)
emit(b"S",str(child.pid).encode())
def kill(number):
 try:os.killpg(child.pid,number)
 except OSError:pass
def pump(stream,tag):
 while True:
  chunk=os.read(stream.fileno(),65536)
  if not chunk:return
  emit(tag,base64.b64encode(chunk))
pumps=[threading.Thread(target=pump,args=(child.stdout,b"O"),daemon=True),threading.Thread(target=pump,args=(child.stderr,b"E"),daemon=True)]
[t.start() for t in pumps]
pending=queue.Queue();closed=[False]
def closing():
 if not closed[0]:
  closed[0]=True;emit(b"C")
def feed():
 while True:
  data=pending.get()
  try:
   if data is None:
    child.stdin.close();closing();return
   child.stdin.write(data);child.stdin.flush()
  except (BrokenPipeError,OSError,ValueError):
   closing();return
if child.stdin is not None:threading.Thread(target=feed,daemon=True).start()
def finish():
 code=child.wait()
 kill(signal.SIGKILL)
 for thread in pumps:thread.join(2)
 emit(b"X",json.dumps({"exitCode":code if code>=0 else None,"signal":-code if code<0 else None}).encode())
 os._exit(0)
threading.Thread(target=finish,daemon=True).start()
while True:
 line=control.readline()
 if not line:
  kill(signal.SIGKILL);break
 line=line.rstrip(b"\n");kind=line[:1]
 if kind==b"D" and child.stdin is not None:pending.put(base64.b64decode(line[1:]))
 elif kind==b"E" and child.stdin is not None:pending.put(None)
 elif kind==b"K":kill(int(line[1:]))
threading.Event().wait()
"""

FS_HELPER = r"""
import base64,fnmatch,json,os,shutil,stat,sys
request=json.loads(sys.stdin.buffer.read());op=request["op"]
MAX_DIR_ENTRIES=10000
MAX_COPY_ENTRIES=10000
MAX_COPY_BYTES=64*1024*1024
class Failure(Exception):
 def __init__(self,code,kind="error"):self.code,self.kind=code,kind
def _protected_check(target,for_remove=False):
 if not target:return
 roots=request.get("protectedRoots") or []
 globs=request.get("protectedGlobs") or []
 ro_mounts=request.get("readOnlyMounts") or []
 allowed_snap=request.get("snapshotRoots") or []
 real_parent=os.path.realpath(os.path.dirname(target) or "/")
 real_target=os.path.join(real_parent,os.path.basename(target)) if os.path.islink(target) else os.path.realpath(target)
 rt_prefix=real_target.rstrip("/")+"/"
 for snap in allowed_snap:
  sr=os.path.realpath(snap)
  if real_target==sr or real_target.startswith(sr.rstrip("/")+"/"):return
 for ro in ro_mounts:
  rr=os.path.realpath(ro)
  if real_target==rr or real_target.startswith(rr.rstrip("/")+"/") or (for_remove and rr.startswith(rt_prefix)):raise Failure("EROFS","invalid")
 for root in roots:
  rr=os.path.realpath(root)
  if real_target==rr or real_target.startswith(rr.rstrip("/")+"/") or (for_remove and rr.startswith(rt_prefix)):raise Failure("EACCES","invalid")
 base=os.path.basename(real_target)
 for pattern in globs:
  if fnmatch.fnmatchcase(base,pattern):raise Failure("EACCES","invalid")
def nofollow(path):
 parts=path.split("/");current=""
 for part in parts[1:]:
  current+="/"+part
  if os.path.islink(current):raise Failure("ELOOP","invalid")
def lst(path):
 try:return os.lstat(path)
 except FileNotFoundError:raise Failure("ENOENT","notfound")
def regular(path,follow):
 if not follow:nofollow(path)
 try:info=os.stat(path) if follow else os.lstat(path)
 except FileNotFoundError:raise Failure("ENOENT","notfound")
 if not stat.S_ISREG(info.st_mode):raise Failure("EISDIR" if stat.S_ISDIR(info.st_mode) else "EINVAL","invalid")
 return info
def b64(data):return base64.b64encode(data).decode()
def copyfile(source,target):
 shutil.copyfile(source,target,follow_symlinks=False);os.chmod(target,stat.S_IMODE(os.lstat(source).st_mode))
def run():
 path=request.get("path");follow=request.get("followSymlinks",True)
 if op=="readFile":
  info=regular(path,follow)
  if info.st_size>8*1024*1024:raise Failure("EFBIG","invalid")
  with open(path,"rb") as stream:return {"dataBase64":b64(stream.read(8*1024*1024+1))}
 if op=="writeFile":
  _protected_check(path)
  if not follow:nofollow(path)
  if not os.path.isdir(os.path.dirname(path) or "/"):raise Failure("ENOENT","notfound")
  raw=base64.b64decode(request["dataBase64"])
  if len(raw)>8*1024*1024:raise Failure("EFBIG","invalid")
  flags=os.O_WRONLY|os.O_CREAT|os.O_TRUNC|(0 if follow else os.O_NOFOLLOW)
  try:fd=os.open(path,flags,0o644)
  except IsADirectoryError:raise Failure("EISDIR","invalid")
  with os.fdopen(fd,"wb") as stream:stream.write(raw)
  return {}
 if op=="open":
  info=regular(path,True)
  if info.st_size>request["remaining"]:raise Failure("EFBIG","invalid")
  for root in request["roots"]:
   try:os.makedirs(root,mode=0o700,exist_ok=True)
   except OSError:continue
   target=os.path.join(root,request["name"])
   if os.path.lexists(target):raise Failure("EEXIST","invalid")
   shutil.copyfile(path,target);return {"size":os.path.getsize(target),"snapshot":target}
  raise Failure("EACCES","error")
 if op=="readBlock":
  try:size=os.path.getsize(request["snapshot"])
  except FileNotFoundError:raise Failure("EBADF","invalid")
  offset,length=request["offset"],request["len"]
  with open(request["snapshot"],"rb") as stream:
   stream.seek(offset);chunk=stream.read(length) if offset<size else b""
  return {"chunk":b64(chunk),"eof":offset>=size or (length>0 and offset+len(chunk)>=size)}
 if op=="close":
  try:os.unlink(request["snapshot"])
  except FileNotFoundError:pass
  return {}
 if op=="getMetadata":
  if not follow:nofollow(os.path.dirname(path))
  try:info=os.stat(path) if follow else os.lstat(path)
  except FileNotFoundError:raise Failure("ENOENT","notfound")
  return {"isDirectory":stat.S_ISDIR(info.st_mode),"isFile":stat.S_ISREG(info.st_mode),"isSymlink":stat.S_ISLNK(info.st_mode),
   "size":info.st_size,"createdAtMs":int(getattr(info,"st_birthtime",0)*1000),"modifiedAtMs":int(info.st_mtime*1000)}
 if op=="canonicalize":
  try:os.stat(path)
  except FileNotFoundError:raise Failure("ENOENT","notfound")
  return {"path":os.path.realpath(path)}
 if op=="readDirectory":
  if not os.path.isdir(path):raise Failure("ENOENT" if not os.path.lexists(path) else "ENOTDIR","notfound" if not os.path.lexists(path) else "invalid")
  names=os.listdir(path)
  if len(names)>MAX_DIR_ENTRIES:raise Failure("EFBIG","invalid")
  entries=[]
  for name in names:
   info=os.lstat(os.path.join(path,name))
   entries.append({"fileName":name,"isDirectory":stat.S_ISDIR(info.st_mode),"isFile":stat.S_ISREG(info.st_mode)})
  return {"entries":entries}
 if op=="createDirectory":
  _protected_check(path)
  if not follow:nofollow(path)
  if request.get("recursive",True):os.makedirs(path,exist_ok=True)
  else:os.mkdir(path)
  return {}
 if op=="remove":
  _protected_check(path,for_remove=bool(request.get("recursive")))
  if os.path.normpath(path)=="/":raise Failure("EPERM","invalid")
  if not follow:nofollow(os.path.dirname(path))
  try:info=os.lstat(path)
  except FileNotFoundError:
   if request.get("force",True):return {}
   raise Failure("ENOENT","notfound")
  if stat.S_ISDIR(info.st_mode):
   if request.get("recursive",True):shutil.rmtree(path)
   else:os.rmdir(path)
  else:os.unlink(path)
  return {}
 if op=="copy":
  source,target=request["sourcePath"],request["destinationPath"]
  _protected_check(target)
  info=lst(source)
  real,goal=os.path.realpath(source),os.path.realpath(target)
  if stat.S_ISLNK(info.st_mode) or not (stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode)):raise Failure("EINVAL","invalid")
  if goal==real or goal.startswith(real.rstrip("/")+"/"):raise Failure("EINVAL","invalid")
  if stat.S_ISREG(info.st_mode):
   if info.st_size>MAX_COPY_BYTES:raise Failure("EFBIG","invalid")
   copyfile(source,target);return {}
  if not request.get("recursive"):raise Failure("EISDIR","invalid")
  total_entries=0;total_bytes=0
  for top,dirs,files in os.walk(source):
   relative=os.path.relpath(top,source);base=target if relative=="." else os.path.join(target,relative)
   _protected_check(base)
   total_entries+=len(dirs)+len(files)
   if total_entries>MAX_COPY_ENTRIES:raise Failure("EFBIG","invalid")
   for name in dirs+files:
    _protected_check(os.path.join(base,name))
    item=os.path.join(top,name);st=os.lstat(item);mode=st.st_mode
    if stat.S_ISLNK(mode) or not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):raise Failure("EINVAL","invalid")
    if stat.S_ISREG(mode):
     total_bytes+=st.st_size
     if total_bytes>MAX_COPY_BYTES:raise Failure("EFBIG","invalid")
  for top,dirs,files in os.walk(source):
   relative=os.path.relpath(top,source);base=target if relative=="." else os.path.join(target,relative)
   os.makedirs(base,exist_ok=True);os.chmod(base,stat.S_IMODE(os.lstat(top).st_mode))
   for name in files:copyfile(os.path.join(top,name),os.path.join(base,name))
  return {}
 if op=="walk":
  options=request["options"];entries=[];errors=[];truncated=False;directories=0;seen=set()
  pending=[(path,0)]
  while pending:
   directory,depth=pending.pop(0)
   if directories>=options["maxDirectories"]:truncated=True;break
   directories+=1
   try:names=sorted(os.listdir(directory))
   except OSError as error:errors.append({"path":directory,"message":type(error).__name__});continue
   seen.add(os.path.realpath(directory))
   for name in names:
    item=os.path.join(directory,name)
    try:info=os.lstat(item)
    except OSError as error:errors.append({"path":item,"message":type(error).__name__});continue
    linked=stat.S_ISLNK(info.st_mode)
    if linked:
     if not options.get("followDirectorySymlinks") or not os.path.isdir(item) or os.path.realpath(item) in seen:continue
    elif not (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode)):continue
    is_dir=os.path.isdir(item)
    if len(entries)>=options["maxEntries"]:truncated=True;pending=[];break
    entries.append({"path":item,"kind":"directory" if is_dir else "file"})
    if is_dir and not (options.get("pruneHiddenDirectories") and name.startswith(".")):
     if depth>=options["maxDepth"]:
      try:
       if os.listdir(item):truncated=True
      except OSError:pass
     else:pending.append((item,depth+1))
  return {"entries":entries,"errors":errors,"truncated":truncated}
 raise Failure("ENOSYS","unsupported")
try:result={"ok":run()}
except Failure as failure:result={"error":{"code":failure.code,"kind":failure.kind}}
except FileNotFoundError:result={"error":{"code":"ENOENT","kind":"notfound"}}
except FileExistsError:result={"error":{"code":"EEXIST","kind":"invalid"}}
except IsADirectoryError:result={"error":{"code":"EISDIR","kind":"invalid"}}
except NotADirectoryError:result={"error":{"code":"ENOTDIR","kind":"invalid"}}
except OSError as error:result={"error":{"code":type(error).__name__,"kind":"error"}}
sys.stdout.write(json.dumps(result))
"""

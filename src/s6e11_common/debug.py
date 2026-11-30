"""Small persistent debug bundles shared by reproduction and own-prediction notebooks."""
import contextvars,importlib.metadata,json,os,platform,re,shutil,sys,time,traceback,uuid,zipfile
from contextlib import contextmanager
from datetime import datetime,timezone
from pathlib import Path

ACTIVE=contextvars.ContextVar('rank_debug_session',default=None)


def clean(value):
    text=str(value)
    text=re.sub(r'(https?://[^\s?]+)\?[^\s]+',r'\1?[query omitted]',text)
    text=re.sub(r'(?i)(bearer\s+)[A-Za-z0-9_.-]+',r'\1[redacted]',text)
    return text


def write(path,value):
    path=Path(path);tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,default=str)+'\n',encoding='utf-8');os.replace(tmp,path)


class Tee:
    def __init__(self,console,file):self.console,self.file=console,file
    def write(self,value):
        self.console.write(value);self.file.write(clean(value));self.file.flush();return len(value)
    def flush(self):self.console.flush();self.file.flush()
    def isatty(self):return False
    @property
    def encoding(self):return 'utf-8'


def bundle(out):
    out=Path(out);paths=[];size=0
    for p in sorted(out.rglob('*')):
        if not p.is_file() or p.is_symlink() or p.suffix not in ['.json','.jsonl','.log','.txt']:continue
        if 'pinned_inputs' in p.parts or p.name=='debug_bundle.zip':continue
        n=p.stat().st_size
        if n>2*2**20 or size+n>10*2**20:continue
        paths.append(p);size+=n
    target=out/'debug_bundle.zip';tmp=out/'debug_bundle.zip.tmp'
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for p in paths:z.write(p,p.relative_to(out).as_posix())
    os.replace(tmp,target)
    return target


class Session:
    def __init__(self,out,name,cfg):
        self.out=Path(out);self.name=name;self.cfg=cfg;self.phase='startup';self.start=time.monotonic();self.run_id=uuid.uuid4().hex[:12]
    def emit(self,event,**values):
        payload=dict(utc=datetime.now(timezone.utc).isoformat(),run_id=self.run_id,event=event,phase=self.phase,
            elapsed_seconds=round(time.monotonic()-self.start,3),free_gib=round(shutil.disk_usage(self.out).free/2**30,3),**values)
        self.events.write(json.dumps(payload,ensure_ascii=False,default=str)+'\n');self.events.flush()
        print(f'[{payload["elapsed_seconds"]:.1f}s] {self.name} | {self.phase} | {event}',flush=True)
    def status(self,state,**extra):
        path=self.out/'status.json';old={}
        if path.exists():
            try:old=json.loads(path.read_text(encoding='utf-8'))
            except (ValueError,OSError):pass
        write(path,dict(**{k:v for k,v in old.items() if k not in ['status','phase','run_id','error','traceback']},
            status=state,phase=self.phase,run_id=self.run_id,**extra))
    def __enter__(self):
        self.out.mkdir(parents=True,exist_ok=True);logs=self.out/'logs';logs.mkdir(exist_ok=True)
        self.log=(logs/'runtime.log').open('a',encoding='utf-8');self.events=(logs/'events.jsonl').open('a',encoding='utf-8')
        self.stdout,self.stderr=sys.stdout,sys.stderr;sys.stdout=Tee(self.stdout,self.log);sys.stderr=Tee(self.stderr,self.log)
        self.token=ACTIVE.set(self);write(self.out/'effective_config.json',self.cfg)
        versions={}
        for name in ['numpy','pandas','scipy','scikit-learn','requests']:
            try:versions[name]=importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:pass
        write(self.out/'runtime.json',dict(python=sys.version,platform=platform.platform(),pid=os.getpid(),versions=versions))
        self.status('RUNNING');self.emit('RUN_START');return self
    def __exit__(self,kind,error,tb):
        try:
            if error is not None:
                trace=clean(''.join(traceback.format_exception(kind,error,tb)))
                (self.out/'last_error.txt').write_text(trace,encoding='utf-8')
                self.emit('RUN_ERROR',error_type=kind.__name__,error=clean(error));self.status('ERROR',error=clean(error),traceback=trace)
                print(trace,file=sys.stderr,flush=True)
            else:self.emit('RUN_COMPLETE');self.status('COMPLETE')
            self.log.flush();self.events.flush();bundle(self.out)
        except OSError as logging_error:
            self.stdout.write('Debug write failed: '+clean(logging_error)+'\n')
            if error is None:raise
        finally:
            ACTIVE.reset(self.token);sys.stdout,sys.stderr=self.stdout,self.stderr;self.log.close();self.events.close()
        return False


def logged(out,name,cfg):return Session(out,name,cfg)


def event(name,**values):
    session=ACTIVE.get()
    if session:session.emit(name,**values)


@contextmanager
def phase(name,**values):
    session=ACTIVE.get();previous=session.phase if session else None;start=time.monotonic()
    if session:session.phase=name;session.status('RUNNING');session.emit('PHASE_START',**values)
    try:yield
    except BaseException:
        # Retain the failing phase for the enclosing exception handler.
        raise
    else:
        if session:session.emit('PHASE_END',seconds=round(time.monotonic()-start,3));session.phase=previous

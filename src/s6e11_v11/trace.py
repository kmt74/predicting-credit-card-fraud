import importlib.metadata,json,os,platform,shutil,sys,threading,time,traceback,uuid,zipfile
from contextlib import contextmanager
from datetime import datetime,timezone
from pathlib import Path
from .core import dump,load,Paused

ACTIVE=None


class Tee:
    def __init__(self,console,file,lock):self.console,self.file,self.lock=console,file,lock
    def write(self,text):
        with self.lock:self.console.write(text);self.file.write(text);self.file.flush()
        return len(text)
    def flush(self):
        with self.lock:self.console.flush();self.file.flush()
    def isatty(self):return False
    @property
    def encoding(self):return 'utf-8'


def event(name,**values):
    if ACTIVE:ACTIVE.event(name,**values)


class Trace:
    def __init__(self,out,cfg):
        self.out=Path(out);self.cfg=cfg;self.start=time.monotonic();self.wall_start=time.time();self.phase='startup';self.lock=threading.RLock();self.stop=threading.Event();self.run_id=uuid.uuid4().hex[:12]
    def event(self,name,**values):
        with self.lock:
            d=dict(values)
            d.update(utc=datetime.now(timezone.utc).isoformat(),run_id=self.run_id,event=name,phase=self.phase,
                seconds=round(time.monotonic()-self.start,3),free_gib=round(shutil.disk_usage(self.out).free/2**30,2))
            self.events.write(json.dumps(d,default=str)+'\n');self.events.flush()
            print(f'[{d["seconds"]:.1f}s] V11 | {self.phase} | {name}',flush=True)
    def heartbeat(self):
        while not self.stop.wait(30):
            dump(self.session,dict(start=self.wall_start,heartbeat=time.time(),elapsed=time.monotonic()-self.start,phase=self.phase))
            self.event('HEARTBEAT')
    def __enter__(self):
        global ACTIVE
        self.out.mkdir(parents=True,exist_ok=True);folder=self.out/'logs';folder.mkdir(exist_ok=True)
        (self.out/'sessions').mkdir(exist_ok=True);self.session=self.out/'sessions'/(self.run_id+'.json')
        dump(self.session,dict(start=self.wall_start,heartbeat=time.time(),elapsed=0.,phase=self.phase))
        self.log=(folder/'runtime.log').open('a',encoding='utf-8');self.events=(folder/'events.jsonl').open('a',encoding='utf-8')
        self.stdout,self.stderr=sys.stdout,sys.stderr;sys.stdout=Tee(self.stdout,self.log,self.lock);sys.stderr=Tee(self.stderr,self.log,self.lock);ACTIVE=self
        versions={}
        for n in ['numpy','pandas','scipy','scikit-learn','lightgbm','xgboost','catboost','torch','tabm']:
            try:versions[n]=importlib.metadata.version(n)
            except importlib.metadata.PackageNotFoundError:pass
        dump(self.out/'runtime.json',dict(python=sys.version,platform=platform.platform(),versions=versions))
        dump(self.out/'effective_config.json',self.cfg);dump(self.out/'status.json',dict(status='RUNNING',phase=self.phase))
        self.thread=threading.Thread(target=self.heartbeat,daemon=True);self.thread.start();self.event('RUN_START');return self
    def __exit__(self,kind,error,tb):
        global ACTIVE
        self.stop.set();self.thread.join()
        try:
            dump(self.session,dict(start=self.wall_start,heartbeat=time.time(),elapsed=time.monotonic()-self.start,phase=self.phase))
            if error:
                state='PAUSED' if isinstance(error,Paused) else 'ERROR';message=''.join(traceback.format_exception(kind,error,tb))
                (self.out/'last_error.txt').write_text(message,encoding='utf-8')
                dump(self.out/'status.json',dict(status=state,phase=self.phase,error=str(error),traceback=message));self.event('RUN_'+state,error=str(error))
            else:dump(self.out/'status.json',dict(status='COMPLETE',phase='complete',smoke=self.cfg['smoke'],public_auc=None));self.event('RUN_COMPLETE')
            self.log.flush();self.events.flush()
            with zipfile.ZipFile(self.out/'debug_bundle.zip','w',zipfile.ZIP_DEFLATED) as z:
                total=0
                for p in sorted(self.out.rglob('*')):
                    if p.is_file() and p.suffix in ['.json','.jsonl','.txt','.log'] and p.stat().st_size<2*2**20 and total<10*2**20:
                        total+=p.stat().st_size;z.write(p,p.relative_to(self.out).as_posix())
        finally:ACTIVE=None;sys.stdout,sys.stderr=self.stdout,self.stderr;self.log.close();self.events.close()
        return False


@contextmanager
def phase(name,**values):
    session=ACTIVE;old=session.phase if session else None;start=time.monotonic()
    if session:session.phase=name;dump(session.out/'status.json',dict(status='RUNNING',phase=name));session.event('PHASE_START',**values)
    try:yield
    except BaseException:raise
    else:
        if session:session.event('PHASE_END',elapsed=time.monotonic()-start);session.phase=old

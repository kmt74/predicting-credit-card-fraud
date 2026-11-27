"""One notebook: raw data -> all-new trained bank -> ensembles -> full refits -> CSV."""
import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parents[1];cells=[];modules={}
def md(s):cells.append(dict(cell_type='markdown',metadata={},source=s.splitlines(keepends=True)))
def code(s):cells.append(dict(cell_type='code',metadata={},source=s.splitlines(keepends=True),outputs=[],execution_count=None))
md('''# S6E11 V10.1.1 — Resume Discovery + Numerical Hotfix, no LLM

**Bootstrap fix:** tự bỏ qua contract snapshot trong debug_bundle và ưu tiên run hiện có trong OUT.
Không thay engine/training config của V10.1; dataset resume đã tạo vẫn dùng được.

**Hotfix results (5).zip:** TabM chạy float32, giới hạn PLE theo bin học từ train, kiểm logits/gradient hữu hạn.
Add Input output V10.0 lỗi cùng competition để giữ13HPO đã xong; tự kế thừa config/seed74 và chỉ chạy lại TabM lỗi.
Migration chỉ nhận đúng source/config/data/packages của run lỗi đã biết; không bỏ qua contract checks.

**Train từ CSV gốc, không cần V4/output cũ và không đọc prediction công cộng.** Add Input competition S6E11, chọn T4×2, FULL, Run All.
Không gọi/train LLM, không GPT tokenizer, không pretrained/foundation weights. Official TabM ở đây train từ random initialization.

Raw lexical/digit/prefix/joint/pooled keys → 14 recipes mới → HPO → DEV crossfit/refit → meta-CV + SELECT → freeze → AUDIT →
**retune + crossfit + refit toàn train** → replay ensemble và rank continuation → submissions.

GLM ×4, class-conditional NB, raw/encoded/residual LightGBM, residual XGBoost, CatBoost native/encoded,
global pairwise ranker và TabM PLE trên encodings mới. Mỗi retained member đều train trong notebook này.

Main không có anchor V4. Các public files0.9572x đã thấy kế thừa bank LM và leaderboard-fit signals; V10 không tuyên bố tái tạo các thông tin đó chỉ bằng train cây lâu hơn.
Public/private AUC của V10 chưa được đo; không bảo đảm0.9555/0.956/0.95726.
''')
code('''from pathlib import Path
import importlib.metadata,json,os,subprocess,sys,traceback
MODE="FULL"  # SMOKE chỉ kiểm vận hành, không submit
HARDWARE="AUTO"  # AUTO probes XGB GPU0/Cat GPU1; GPU requires probes, CPU explicit fallback
SESSION_HOURS=10.0
TOTAL_HOURS=26.0
INSTALL_DEPENDENCIES=True
INCLUDE_TABM=True
INCLUDE_GLOBAL_RANKER=True
INPUT_ROOT=Path("/kaggle/input")
COMPETITION_ROOT=None
OUT=Path("/kaggle/working/v10_run")
CODE_DIR=Path("/kaggle/working/v10_code")
RESUME_FROM=None
MODEL_SEEDS=None  # NEW run uses[20]; resume inherits exact prior seeds (e.g.[74])
PREVIOUS_CONFIG=None
def find_resume_output(input_root,out,explicit=None):
    """A debug ZIP contains contract snapshots, not a resumable training run."""
    revisions={"v10-fresh-1.0","v10-fresh-1.1"}
    def inspect(folder):
        path=Path(folder).resolve()
        try:revision=json.loads((path/"run_contract.json").read_text(encoding="utf-8"))["config"]["revision"]
        except (KeyError,TypeError,ValueError,OSError):return path,False,False
        known=isinstance(revision,str) and revision in revisions
        return path,known,known and (path/"roles.npz").is_file()
    if explicit is not None:
        path,known,complete=inspect(explicit)
        assert complete,f"RESUME_FROM must point to complete V10 output with run_contract.json and roles.npz: {path}"
        return path,[]
    if (Path(out)/"run_contract.json").is_file():
        path,known,complete=inspect(out)
        assert complete,f"Existing OUT is incomplete or unsupported; preserve/check this output: {path}"
        return path,[]
    discovered=set();candidates=set()
    for p in Path(input_root).rglob("run_contract.json"):
        path,known,complete=inspect(p.parent)
        if known:discovered.add(path)
        if complete:candidates.add(path)
    # Kaggle may automatically extract debug_bundle.zip below its owning run.
    # Retain the complete outer run, even if a nested diagnostic copy has roles.
    matches=sorted(p for p in candidates if not any(q in p.parents for q in candidates))
    ignored=sorted(discovered-set(matches))
    assert len(matches)<=1,f"Multiple complete V10 runs; set RESUME_FROM to one: {matches}"
    if not matches and discovered:
        raise ValueError(f"Only incomplete/debug contract snapshots found. Add full V10 output including roles.npz and caches: {sorted(discovered)}")
    return (matches[0] if matches else None),ignored
OUT.mkdir(parents=True,exist_ok=True);(OUT/"logs").mkdir(exist_ok=True)
try:
    assert MODE in ["FULL","SMOKE"] and HARDWARE in ["AUTO","CPU","GPU"]
    RESUME_FROM,IGNORED_RESUME_SNAPSHOTS=find_resume_output(INPUT_ROOT,OUT,RESUME_FROM)
    print("Resume root:",RESUME_FROM,"ignored snapshots:",[str(p) for p in IGNORED_RESUME_SNAPSHOTS])
    previous=RESUME_FROM or (OUT if (OUT/"run_contract.json").exists() else None)
    if previous:
        PREVIOUS_CONFIG=json.loads((Path(previous)/"run_contract.json").read_text())["config"]
        assert PREVIOUS_CONFIG["smoke"]==(MODE=="SMOKE"),"Keep MODE from previous run"
        assert PREVIOUS_CONFIG["hardware"]==HARDWARE,"Keep HARDWARE from previous run"
        assert PREVIOUS_CONFIG["include_neural"]==INCLUDE_TABM and PREVIOUS_CONFIG["include_ranker"]==INCLUDE_GLOBAL_RANKER,"Keep model bank from previous run"
    if MODEL_SEEDS is None:MODEL_SEEDS=PREVIOUS_CONFIG["model_seeds"] if PREVIOUS_CONFIG else [20]
    if PREVIOUS_CONFIG:assert MODEL_SEEDS==PREVIOUS_CONFIG["model_seeds"],"Keep prior model seeds on resume"
    if INCLUDE_TABM:
        import torch
        from packaging.version import Version
        assert Version(torch.__version__.split('+')[0])>=Version("2.3"),"Use a Kaggle CUDA image with Torch>=2.3; do not replace CUDA Torch with CPU wheels"
    requirements={"numpy":"numpy>=1.26,<3","pandas":"pandas>=2.1,<4","scipy":"scipy>=1.11,<2",
        "scikit-learn":"scikit-learn>=1.6,<2","joblib":"joblib>=1.3","lightgbm":"lightgbm>=4.6,<5",
        "xgboost":"xgboost>=2.1,<4","catboost":"catboost==1.2.8","threadpoolctl":"threadpoolctl>=3"}
    if INCLUDE_TABM:requirements.update({"tabm":"tabm==0.0.3","rtdl-num-embeddings":"rtdl-num-embeddings==0.0.12"})
    if previous:
        versions=json.loads((Path(previous)/"run_contract.json").read_text())["versions"]
        if INCLUDE_TABM:assert versions["torch"]==torch.__version__,"Keep exact Torch version on resume"
        for name,version in versions.items():
            if name!="torch":requirements[name]=name+"=="+version
    if INSTALL_DEPENDENCIES:
        from packaging.requirements import Requirement
        missing=[]
        for name,spec in requirements.items():
            try:version=importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:version=None
            if version is None or version not in Requirement(spec).specifier:missing.append(spec)
        if missing:
            with (OUT/"logs/setup.log").open("a",encoding="utf-8") as stream:
                subprocess.run([sys.executable,"-m","pip","install","--no-cache-dir",*missing],stdout=stream,stderr=subprocess.STDOUT,check=True)
    CODE_DIR.mkdir(parents=True,exist_ok=True);(CODE_DIR/"s6e11_v10").mkdir(exist_ok=True)
except Exception:
    error=traceback.format_exc();(OUT/"last_error.txt").write_text(error,encoding="utf-8")
    (OUT/"status.json").write_text(json.dumps(dict(status="ERROR",phase="setup",traceback=error),indent=2));raise
print("V10.1.1 fresh train",MODE,"hardware",HARDWARE,"resume",RESUME_FROM,"seeds",MODEL_SEEDS)
''')
md('''## Engine và phạm vi compute

Default FULL:5folds,3innerencoding/teacherfolds,1seed,4HPOtrials/model với time caps, tối đa6000boostingrounds và40NNepochs.
Trials/rounds/epochs là maximum, early stopping có thể giảm. DEV HPO được chọn trên DEV; internal OOF là conditional on HPO, không được quảng cáo là nested base HPO CV.
Fresh DEV/SELECT/AUDIT≈90/5/5, không reuse role IDs của V4. SELECT chọn inference fold/full/half và correction sau meta-CV; AUDIT chỉ report sau freeze.

XGB/ranker/TabM dùng GPU0, Cat dùng GPU1 nếu probes pass; CPU GLM/LGB. Hai task slots có GPU locks, không coi2T4là một32GBGPU.
10h/session,26h/total là soft budget, không phải benchmark hay xác nhận quota. Session có thể PAUSED; giữ toàn output để resume.
Dense designs chỉ ở RAM với bounded cache, không ghi hàng loạt dense arrays. Không lấy trial thất bại làm COMPLETE.
''')
for p in sorted((root/'src/s6e11_v10').glob('*.py')):
    name=p.relative_to(root/'src').as_posix();source=p.read_text(encoding='utf-8');modules[name]=hashlib.sha256(source.encode()).hexdigest()
    code('%%writefile /kaggle/working/v10_code/'+name+'\n'+source)
code('''if str(CODE_DIR) not in sys.path:sys.path.insert(0,str(CODE_DIR))
from s6e11_v10.core import defaults,dump
cfg=defaults(MODE=="SMOKE")
if PREVIOUS_CONFIG:
    cfg.update(PREVIOUS_CONFIG)
    cfg["revision"]="v10-fresh-1.1"
cfg.update(input_root=str(INPUT_ROOT),competition_root=str(COMPETITION_ROOT) if COMPETITION_ROOT else None,
    out=str(OUT),resume_from=str(RESUME_FROM) if RESUME_FROM else None,hardware=HARDWARE,
    session_hours=SESSION_HOURS,total_hours=TOTAL_HOURS,include_neural=INCLUDE_TABM,include_ranker=INCLUDE_GLOBAL_RANKER,
    model_seeds=MODEL_SEEDS)
# Change HPO trials/folds/seeds/epochs only BEFORE a new run. Same config required for resume.
dump(OUT/"launch_config.json",cfg)
env=dict(os.environ);env["PYTHONPATH"]=str(CODE_DIR)+os.pathsep+env.get("PYTHONPATH","")
result=subprocess.run([sys.executable,"-u","-m","s6e11_v10.run","--config",str(OUT/"launch_config.json")],env=env)
status=json.loads((OUT/"status.json").read_text());print(json.dumps(status,indent=2))
assert result.returncode in [0,75],"Read status.json/last_error.txt or send debug_bundle.zip: wrapper assertion is not the original error"
''')
md('''## Các file để đánh giá và ensemble cuối

- `submission.csv`: **ensemble từ bank train mới**, policy/postprocessor đã freeze trước AUDIT; không copy anchor V4.
- `submission_before_rank_fusion.csv`: cùng model/stack trước bước rank continuation/zones.
- `submission_additive_control.csv`, từng `submission_<model>__s<seed>.csv`: các nhánh đối chứng train mới.
- `submission_fold_ensemble.csv`, `submission_full_refit_ensemble.csv`: xem ảnh hưởng full refit/inference.
- `prediction_bank.npz`: genuine base crossfit predictions và test margins theo ID để tái ensemble; OOF conditional on HPO.
- `audit_report.json`, `ensemble/meta_cv.json`, `ensemble/selection_frozen.json`, `full_refit_manifest.json`: evidence và training rows thực.
- `feature_manifest.json`, `hardware.json`, `model_plan.json`: feature và backend thực tế.
- `logs/runtime.log`, `logs/events.jsonl`, `last_error.txt`, `status.json`, `debug_bundle.zip`: debug gốc + heartbeat30s.

Chỉ submit khi status COMPLETE và smoke=false. PAUSED cần output đầy đủ + cùng competition/code/config/packages; completed trials/folds/model predictions được reuse.
Không có mid-tree checkpoint; một booster fit đang dở có thể phải chạy lại. TabM có batch/epoch checkpoint. Không đổi release giữa resume.
Full refit replay recipe đã freeze, học lại meta weights/clip scale/zone boundaries trên full training; không báo lại AUDIT bằng model đã học AUDIT.
''')
code('''if status["status"]=="COMPLETE":
    print((OUT/"audit_report.json").read_text())
    print((OUT/"ensemble/selection_frozen.json").read_text())
    print("Main:",OUT/"submission.csv","debug:",OUT/"debug_bundle.zip")
else:print("Preserve full output for resume/debug:",OUT)
''')
for i,c in enumerate(cells):c['id']=f'v10-{i:03d}'
nb=dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),
    language_info=dict(name='python',version='3.13'),kaggle=dict(isGpuEnabled=True,isInternetEnabled=True)))
p=root/'notebooks/v10_fresh_train_full_ensemble_no_llm.ipynb';p.write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n',encoding='utf-8',newline='\n')
report=root/'reports/v10';report.mkdir(exist_ok=True)
(report/'source_manifest.json').write_text(json.dumps(dict(revision='v10-fresh-1.1',modules=modules,notebook_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
    runtime_LLM=False,public_predictions=False,V4_input=False),indent=2)+'\n',encoding='utf-8',newline='\n')
print('Built V10:',len(cells),'cells,',len(modules),'modules')

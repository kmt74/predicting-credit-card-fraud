"""Build the independent, self-contained local tabular experiment notebook."""
import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parents[1];cells=[];sources={}
def md(s):cells.append(dict(cell_type='markdown',metadata={},source=s.splitlines(keepends=True)))
def code(s):cells.append(dict(cell_type='code',metadata={},source=s.splitlines(keepends=True),outputs=[],execution_count=None))
md('''# S6E11 — Local Tabular Lab: TabICLv2 + TabM + FT-style Transformer

Notebook riêng, không cần output LONG/V5. Add Input **competition S6E11**; thêm **V4 output** nếu muốn giữ FIT/SELECT/AUDIT để ghép cây sau.
Chọn **GPU T4 ×2**, Internet On để cài package/tải TabICL checkpoint công khai lần đầu. Không gọi LLM hay API dự đoán bên ngoài.

Default: TabICLv2 local (ICL) + official TabM PLE + official TabM periodic + FT-style nhỏ train từ đầu.
TabH2O local là nhánh tùy chọn, cần weights đã có quyền truy cập và Torch≥2.10. Không tự dùng token, gọi API H2O hay vượt quyền tải weights.
Model transformer cho bảng không phải language model. Foundation models làm inference trên context; notebook **không gọi đó là gradient fine-tuning**.

Tuning trong FIT → FIT OOF và model FIT-only → SELECT/AUDIT predictions → full-data refit/context pool → từng CSV + tabular blend.
Không train cây trong notebook này. Không bảo đảm public AUC tăng; hãy đánh giá phần bổ sung khi blend với cây trên common held-out IDs.
''')
code('''from pathlib import Path
import importlib.metadata, json, os, subprocess, sys
from packaging.version import Version

MODE = "FULL"  # FULL or SMOKE. Never submit SMOKE output.
INSTALL_DEPENDENCIES = True
FAMILIES = ["tabicl", "tabm_ple", "tabm_periodic", "ft_transformer"]
RUN_TABH2O = False
TABH2O_DIR = None  # directory in Add Input containing config.json + model.safetensors
TABICL_CHECKPOINT = None  # optional local tabicl-classifier-v2-20260212.ckpt in Add Input
ALLOW_WEIGHT_DOWNLOAD = True  # TabICL only; predictions always run locally
SESSION_HOURS = 10.0
INPUT_ROOT = Path("/kaggle/input")
OUT = Path("/kaggle/working/tabular_run")
CODE_DIR = Path("/kaggle/working/tabular_code")
COMPETITION_ROOT = None
BASELINE_ROOT = None  # auto-detect V4 role files; leave absent for independent roles
RESUME_FROM = None  # only this Tabular Lab release, never LONG/V4/V5 output
assert MODE in ["FULL", "SMOKE"]
if RUN_TABH2O and "tabh2o" not in FAMILIES:FAMILIES.append("tabh2o")
assert FAMILIES and len(set(FAMILIES))==len(FAMILIES)
assert set(FAMILIES)<={"tabicl","tabh2o","tabm_ple","tabm_periodic","ft_transformer"}

if RESUME_FROM is None:
    candidates=[]
    for p in INPUT_ROOT.rglob("RUN_CONTRACT.json"):
        try:
            if json.loads(p.read_text())["config"]["revision"]=="tabular-local-1.0":candidates.append(p.parent)
        except (KeyError,ValueError,OSError):pass
    candidates=[p for p in candidates if not any(q in p.parents for q in candidates)]
    assert len(candidates)<=1,f"Set RESUME_FROM: {candidates}"
    if candidates:RESUME_FROM=candidates[0]

import torch
assert Version(torch.__version__.split('+')[0])>=Version("2.2"),"Use a Kaggle image with Torch>=2.2; do not replace CUDA Torch in this notebook"
if "tabh2o" in FAMILIES:
    assert sys.version_info>=(3,12) and Version(torch.__version__.split('+')[0])>=Version("2.10"),"TabH2O local needs Python>=3.12 and Torch>=2.10. Other families run without h2ofm."
requirements={"numpy":"numpy>=1.26,<3","pandas":"pandas>=2.1,<4","scipy":"scipy>=1.11,<2",
 "scikit-learn":"scikit-learn>=1.6,<2","joblib":"joblib>=1.3","tabm":"tabm==0.0.3",
 "rtdl-num-embeddings":"rtdl-num-embeddings==0.0.12","tabicl":"tabicl==2.2.0",
 "einops":"einops>=0.7,<1","huggingface-hub":"huggingface-hub>=0.34,<1","safetensors":"safetensors>=0.6.2"}
saved=RESUME_FROM or (OUT if (OUT/"RUN_CONTRACT.json").exists() else None)
if saved:
    versions=json.loads((Path(saved)/"RUN_CONTRACT.json").read_text())["versions"]
    assert versions["torch"]==torch.__version__,"Keep exact Torch version for resume"
    for name,version in versions.items():
        if name!="torch":requirements[name]=name+"=="+version
if INSTALL_DEPENDENCIES:
    from packaging.requirements import Requirement
    missing=[]
    for name,spec in requirements.items():
        try:version=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:version=None
        if version is None or version not in Requirement(spec).specifier:missing.append(spec)
    if missing:subprocess.run([sys.executable,"-m","pip","install","--no-cache-dir",*missing],check=True)
    if "tabh2o" in FAMILIES:
        if importlib.metadata.version("torch")!=torch.__version__:raise RuntimeError("Restart kernel after a package change")
        try:h2o_version=importlib.metadata.version("h2ofm")
        except importlib.metadata.PackageNotFoundError:h2o_version=None
        if h2o_version!="0.43.1":subprocess.run([sys.executable,"-m","pip","install","--no-cache-dir","--no-deps","h2ofm==0.43.1"],check=True)
CODE_DIR.mkdir(parents=True,exist_ok=True);(CODE_DIR/"s6e11_tabular").mkdir(exist_ok=True)
print("Torch",torch.__version__,"GPUs",torch.cuda.device_count(),"families",FAMILIES,"resume",RESUME_FROM)
''')
md('''## Engine local

TabICL: context sizes32K/65K, all-positive vs natural-prior control, raw vs precision, 2context bags and4internal estimators in FULL.
Neural: TabM uses official package and numerical embedding modules; FT-style is a compact implementation inspired by RTDL, not an exact paper reproduction.
Unweighted BCE baseline; one weight2control with intercept correction. No SMOTE, forced50/50sampling, LLM features or community prediction input.
''')
for p in sorted((root/'src/s6e11_tabular').glob('*.py')):
    name=p.relative_to(root/'src').as_posix();s=p.read_text(encoding='utf-8');sources[name]=hashlib.sha256(s.encode()).hexdigest()
    code('%%writefile /kaggle/working/tabular_code/'+name+'\n'+s)
code('''if str(CODE_DIR) not in sys.path:sys.path.insert(0,str(CODE_DIR))
from s6e11_tabular.common import defaults, dump
from s6e11_tabular.data import find_root, ROLE_FILES
COMPETITION_ROOT=find_root(INPUT_ROOT,["train.csv","test.csv","sample_submission.csv"],COMPETITION_ROOT)
BASELINE_ROOT=find_root(INPUT_ROOT,list(ROLE_FILES.values()),BASELINE_ROOT,optional=True)
if "tabicl" in FAMILIES:
    if TABICL_CHECKPOINT is None:
        matches=sorted(INPUT_ROOT.rglob("tabicl-classifier-v2-20260212.ckpt"))
        assert len(matches)<=1,f"Set TABICL_CHECKPOINT: {matches}"
        if matches:TABICL_CHECKPOINT=matches[0]
    if TABICL_CHECKPOINT is None:
        assert ALLOW_WEIGHT_DOWNLOAD,"Attach TabICL checkpoint as input"
        from huggingface_hub import hf_hub_download
        TABICL_CHECKPOINT=Path(hf_hub_download("jingang/TabICL","tabicl-classifier-v2-20260212.ckpt",
            revision="4dcd344ece2c00be9e831fdd35bed57b5ad83e19",cache_dir=str(OUT/"pretrained")))
if "tabh2o" in FAMILIES:
    assert TABH2O_DIR is not None,"Attach authorized TabH2O weights and set TABH2O_DIR; no H2O prediction API is used"
    assert all((Path(TABH2O_DIR)/n).is_file() for n in ["config.json","model.safetensors"])
cfg=defaults(MODE=="SMOKE")
cfg.update(out=str(OUT),competition_root=str(COMPETITION_ROOT),baseline_root=str(BASELINE_ROOT) if BASELINE_ROOT else None,
    families=FAMILIES,tabicl_checkpoint=str(TABICL_CHECKPOINT) if TABICL_CHECKPOINT else None,
    tabh2o_dir=str(TABH2O_DIR) if TABH2O_DIR else None,session_hours=SESSION_HOURS,
    allow_weight_download=ALLOW_WEIGHT_DOWNLOAD,resume_from=str(RESUME_FROM) if RESUME_FROM else None)
# FULL defaults: 3 FIT folds, 2 seeds, 3 neural trials, maximum80epochs, patience12.
# Edit cfg here before a NEW run if desired. Keep it unchanged on resume.
OUT.mkdir(parents=True,exist_ok=True);dump(OUT/"launch_config.json",cfg)
print(json.dumps(cfg,indent=2));print("V4 role alignment:",BASELINE_ROOT)
''')
md('''## Run All

Two T4s run independent family processes; each model uses one GPU. Model weights and query batches are checkpointed.
Numeric feature arrays and KV caches are not serialized into output. No per-epoch model copies, only current last/best checkpoints.
Disk reserve1GiB and session cap stop as PAUSED; keep full tabular_run and original inputs to resume with identical source/config/weights/packages.
Runtime depends on model/context/early stopping. 10h is a session cap, not a promise to finish all families in10h.
''')
code('''env=dict(os.environ);env["PYTHONPATH"]=str(CODE_DIR)+os.pathsep+env.get("PYTHONPATH","")
result=subprocess.run([sys.executable,"-u","-m","s6e11_tabular.run","--config",str(OUT/"launch_config.json")],env=env)
status=json.loads((OUT/"status.json").read_text());print(json.dumps(status,indent=2))
assert result.returncode in [0,75],"Read tabular_run/status.json and logs/<family>.log for the original error"
''')
md('''## Predictions để ghép cây sau

- `select_predictions_tabular.csv`, `audit_predictions_tabular.csv`: ID/label/pred từng nhánh, models chỉ học từ FIT.
- `oof_fit_tabular.csv`: OOF trong FIT, conditional on inner-FIT-selected params/epochs; không phải nested HPO estimate.
- `test_predictions_tabular.csv`, `submission_<family>.csv`: full refit cho scratch models; full eligible context pool cho foundation models (mỗi context vẫn là subset).
- `submission_<family>_fit_reference.csv`: cùng training regime FIT-only như held-out. `..._fold_reference.csv`: mean FIT-fold models.
- `submission_tabular.csv`: best single/pair/all mean candidate chọn trên SELECT và freeze trước AUDIT report. Chưa phải ensemble với cây.
- `role_map.csv`, per-family `fold_map.csv`, `BLEND_CONTRACT.json`: dùng để kiểm ID/role provenance khi ghép cây.

Chỉ submit khi COMPLETE và smoke=false. Không chọn weight trên test/public LB. Với tree chỉ có submission CSV, cần thêm predictions trên đúng SELECT/AUDIT để chọn blend có cơ sở.
Nếu không thêm V4 roles, notebook tạo roles mới: tree cần train lại theo role_map này trước khi so/blend held-out.

Nguồn: [Kaggle TabH2O](https://www.kaggle.com/code/jesucristo/tabh2o-for-predicting-credit-card-fraud),
[TabH2O local](https://huggingface.co/h2oai/tabh2o-v1.1), [TabICLv2](https://github.com/soda-inria/tabicl),
[TabM](https://github.com/yandex-research/tabm), [numeric embeddings](https://github.com/yandex-research/rtdl-num-embeddings),
[FT-Transformer](https://github.com/yandex-research/rtdl-revisiting-models).
''')
code('''if status["status"]=="COMPLETE":
    print((OUT/"frozen_tabular_blend.json").read_text())
    print((OUT/"evaluation.json").read_text())
    print("Main:",OUT/"submission_tabular.csv")
else:print("Keep full output for resume; inspect status and family logs:",OUT)
''')
for j,c in enumerate(cells):c['id']=f'tabular-{j:03d}'
nb=dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),
    language_info=dict(name='python',version='3.13'),kaggle=dict(isGpuEnabled=True,isInternetEnabled=True)))
target=root/'notebooks/tabular_local_t4x2_no_llm.ipynb';target.write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n',encoding='utf-8',newline='\n')
reports=root/'reports/tabular';reports.mkdir(exist_ok=True)
(reports/'source_manifest.json').write_text(json.dumps(dict(revision='tabular-local-1.0',modules=sources,
    notebook_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),prediction_API=False,LLM=False),indent=2)+'\n',encoding='utf-8',newline='\n')
print('Built',len(cells),'cells,',len(sources),'modules')

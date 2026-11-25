"""Build a single self-contained FULL-default LONG notebook without changing V6.2."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];cells=[];hashes={}
def md(s):cells.append(dict(cell_type='markdown',metadata={},source=s.splitlines(keepends=True)))
def code(s):cells.append(dict(cell_type='code',metadata={},source=s.splitlines(keepends=True),outputs=[],execution_count=None))
md('''# S6E11 V6 LONG — một người, toàn pipeline, không LLM

**Đây là notebook train, không chỉ plan.** Add Input **competition S6E11 gốc + output V4 COMPLETE của nhóm**, chọn **T4 ×2**, giữ FULL, Save & Run All.
Không cần 3 người, clone GitHub, GPT/Kaggle API key hoặc output V5/V6.2. Không dùng neural, pretrained/foundation weights hay prediction cộng đồng.

Raw/precision/drift → legacy GLM + hierarchical/flat TE + sparse spline/OHE → LGB/Cat/XGB/ranking/EBM/sampler controls → broad HPO →
library ≤3 nhánh mới → confirmation cả pipeline trong FIT → FIT crossfit stack → nested SELECT wrapper/freeze →
**full-data crossfit + full refit** → ensemble/inference → CSV và manifest.

Public V4 anchor **0.95146** theo ảnh nhóm. LONG chưa có public score; mục tiêu 0.9555–0.956 chưa được bảo đảm.
Chỉ COMPLETE + smoke=false mới là full run. Main có thể giữ anchor nếu gate không đủ evidence.
''')
code('''from pathlib import Path
import csv, importlib.metadata, importlib.util, json, os, subprocess, sys

MODE = "FULL"
HARDWARE = "AUTO"  # AUTO probes GPU; CPU fallback is printed/reported. GPU requires both GPU probes to pass.
SESSION_HOURS = 10.0
TOTAL_HOURS = 26.0
INSTALL_DEPENDENCIES = True
INPUT_ROOT = Path("/kaggle/input")
OUT = Path("/kaggle/working/long_run")
CODE_DIR = Path("/kaggle/working/long_code")
COMPETITION_ROOT = None
BASELINE_ROOT = None
RESUME_FROM = None
assert MODE in ["FULL", "SMOKE"] and HARDWARE in ["AUTO", "CPU", "GPU"]

# Find compatible LONG output first so resume can install its exact recorded package versions.
if RESUME_FROM is None:
    resumes=[]
    for p in INPUT_ROOT.rglob("contract.json"):
        try:
            if json.loads(p.read_text()).get("config",{}).get("revision")=="long-1.0":resumes.append(p.parent)
        except (ValueError,OSError):pass
    assert len(resumes)<=1, f"Set RESUME_FROM explicitly: {resumes}"
    if resumes:RESUME_FROM=resumes[0]

requirements={"numpy":"numpy>=1.26,<3","pandas":"pandas>=2.1,<4","scikit-learn":"scikit-learn>=1.6,<2",
 "scipy":"scipy>=1.11,<2","joblib":"joblib>=1.3","threadpoolctl":"threadpoolctl>=3",
 "optuna":"optuna>=4.5,<6","lightgbm":"lightgbm>=4.6,<5","xgboost":"xgboost>=2.1,<4",
 "catboost":"catboost==1.2.8","interpret-core":"interpret-core==0.7.8"}
if INSTALL_DEPENDENCIES:
    from packaging.requirements import Requirement
    pinned=RESUME_FROM or (OUT if (OUT/"runtime_contract.json").exists() else None)
    if pinned is not None and (pinned/"runtime_contract.json").exists():
        requirements={name:name+"=="+version for name,version in json.loads((pinned/"runtime_contract.json").read_text())["versions"].items()}
    missing=[]
    for name,spec in requirements.items():
        try:installed=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:installed=None
        if installed is None or installed not in Requirement(spec).specifier:missing.append(spec)
    if missing:subprocess.run([sys.executable,"-m","pip","install","--disable-pip-version-check",*missing],check=True)
CODE_DIR.mkdir(parents=True,exist_ok=True)
(CODE_DIR/"s6e11_v6").mkdir(exist_ok=True)
(CODE_DIR/"s6e11_long").mkdir(exist_ok=True)
print("LONG 1.0",MODE,"hardware",HARDWARE,"resume",RESUME_FROM)
''')
md('''## Engine nhúng

FULL mở 8 họ M0–M7 và các controls. M3 tối đa 48 trial; Cat 32; XGB BCE 32 + ranking 12; sparse 18; hierarchical 12; EBM 4.
Mỗi họ và toàn broad HPO đều có time cap; số trial là maximum. Chỉ shortlist được train nhiều vòng/full, không ép mọi thử nghiệm yếu chạy hết quota.
GPU0 XGB/ranking, GPU1 Cat nếu probe pass; CPU queue cho encoding/GLM/sparse/LGB/EBM. Không coi 2 T4 là một GPU 32GB.

Session 10h, tổng 26h là budget danh nghĩa, không phải benchmark hoặc xác nhận quota còn đủ. Broad search dành phần reserve cho final.
Trước confirmation, cost estimate có thể khóa scope 2 nhánh mới/1seed thay cho 3/2; report ghi rõ, không đổi giữa folds.
''')
shared=['__init__.py','core.py','data.py','features.py','lineage.py','blend.py']
paths=[ROOT/'src/s6e11_v6'/n for n in shared]+sorted((ROOT/'src/s6e11_long').glob('*.py'))
for p in paths:
    name=p.relative_to(ROOT/'src').as_posix();source=p.read_text(encoding='utf-8-sig');hashes[name]=hashlib.sha256(source.encode()).hexdigest()
    code('%%writefile /kaggle/working/long_code/'+name+'\n'+source)
md('''## Input

V4 cần oof_fit_v4.csv, select_predictions.csv, audit_predictions.csv và submission_logistic_rank.csv.
Giữ toàn output V4 để tránh dùng nhầm version. Anchor development đúng a0.5|logistic_rank.
SMOKE chỉ dành kiểm vận hành, không submit. Không dùng raw reconstructed làm final input.
''')
code('''if COMPETITION_ROOT is None:
    matches=[]
    for p in INPUT_ROOT.rglob("train.csv"):
        with p.open(encoding="utf-8-sig",newline="") as f:cols=next(csv.reader(f))
        if len(cols)==26 and "is_fraud" in cols and "amount_usd" in cols and (p.parent/"test.csv").exists() and (p.parent/"sample_submission.csv").exists():matches.append(p.parent)
    assert len(matches)==1,f"Set COMPETITION_ROOT explicitly: {matches}"
    COMPETITION_ROOT=matches[0]
if BASELINE_ROOT is None and MODE=="FULL":
    matches=sorted({p.parent for p in INPUT_ROOT.rglob("oof_fit_v4.csv")})
    assert len(matches)==1,f"Add V4 COMPLETE output or set BASELINE_ROOT: {matches}"
    BASELINE_ROOT=matches[0]
print("Competition",COMPETITION_ROOT,"V4",BASELINE_ROOT,"Output",OUT)
''')
md('''## Chạy từ đầu đến cuối

Stdout mỗi phút ghi phase; failures từng trial được lưu. PAUSED giữ toàn output rồi resume; một CPU fit đang chạy có thể vượt soft deadline.
Checkpoint theo completed trial/bag/fold; không hứa resume giữa từng tree hoặc bitwise retrain GPU. Dense design arrays có thể được xóa sau khi stage xong để tiết kiệm disk; raw bank/transforms/model/prediction vẫn giữ.
''')
code('''env=dict(os.environ)
env["PYTHONPATH"]=str(CODE_DIR)+os.pathsep+env.get("PYTHONPATH","")
cmd=[sys.executable,"-u","-m","s6e11_long.run","--input-root",str(INPUT_ROOT),"--competition-root",str(COMPETITION_ROOT),
     "--out",str(OUT),"--hardware",HARDWARE,"--session-hours",str(SESSION_HOURS),"--total-hours",str(TOTAL_HOURS)]
if BASELINE_ROOT is not None:cmd += ["--baseline-root",str(BASELINE_ROOT)]
if RESUME_FROM is not None:cmd += ["--resume-from",str(RESUME_FROM)]
if MODE=="SMOKE":cmd += ["--smoke"]
result=subprocess.run(cmd,env=env)
status=json.loads((OUT/"status.json").read_text())
print(json.dumps(status,ensure_ascii=False,indent=2))
assert result.returncode in [0,75],"ERROR: inspect status.json and logs/trial artifacts"
''')
md('''## Kết quả và resume

**Lấy long_run/submission.csv chỉ khi COMPLETE và smoke=false.** Còn submission_challenger.csv, submission_anchor.csv,
submission_long_fold/full/half.csv và từng base full-refit. Chỉ main qua gate mới được coi là candidate thay anchor; không tự gọi đã thắng public.

Gate: nested SELECT outer delta ≥.00015, CI90 lower>0, ít nhất4/5fold tăng; có CI95. V4 weight có thể về0.
Wrapper freeze trước AUDIT; historical AUDIT vẫn là reused development. Confirmation kiểm cả pipeline trong FIT, không ghép V4 vào folds mới.
Internal crossfit sau HPO là conditional; internal meta search không tự là independent validation của stack.

PAUSED: Save output, Add Input **toàn long_run** cùng competition + V4, chạy lại đúng notebook/mode/hardware/packages.
Chỉ LONG1.0 output resume được; không dùng V6.2/v5 output như checkpoint LONG. Nếu nhiều phiên, đặt RESUME_FROM.
Trial đang dở chạy lại; caches hoàn tất có hash. Không sửa source/config giữa các phiên.

REPORTS: data_profile.json, feature_manifest.json, research/screen.json, broad/*/trials.json, library.json,
confirmation/report.json, fit_pipeline/meta_recipe.json, wrapper/frozen.json, audit_report.json, full_pipeline/, submission_manifest.json.
Giữ toàn output khi gửi debug. Không có LLM/network model loading; Internet chỉ cài packages.
''')
code('''if status["status"]=="COMPLETE":
    import pandas as pd
    print((OUT/"research/library.json").read_text())
    print((OUT/"wrapper/frozen.json").read_text())
    print((OUT/"audit_report.json").read_text())
    display(pd.DataFrame(json.loads((OUT/"submission_manifest.json").read_text())["files"]))
    print("Main:",OUT/"submission.csv")
else:print("Giữ toàn bộ output để resume hoặc debug:",OUT)
''')
for i,c in enumerate(cells):c['id']=f'long-{i:03d}'
nb=dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),
    language_info=dict(name='python',version='3.12'),kaggle=dict(isGpuEnabled=True,isInternetEnabled=True)))
target=ROOT/'notebooks/v6_long_all_in_one_no_llm.ipynb'
target.write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n',encoding='utf-8',newline='\n')
out=ROOT/'reports/long';out.mkdir(exist_ok=True)
(out/'source_manifest.json').write_text(json.dumps(dict(revision='long-1.0',module_sha256=hashes,
    notebook_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),no_llm=True,neural=False),indent=2)+'\n',newline='\n')
print('Built LONG',len(cells),'cells,',len(hashes),'embedded modules')

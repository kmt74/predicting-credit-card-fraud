"""Standalone own-prediction adapter; no public artifact/download module embedded."""
import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parents[1];cells=[];modules={}
def md(s):cells.append(dict(cell_type='markdown',metadata={},source=s.splitlines(keepends=True)))
def code(s):cells.append(dict(cell_type='code',metadata={},source=s.splitlines(keepends=True),outputs=[],execution_count=None))
md('''# S6E11 — Own Rank Fusion V8

Áp dụng rank fusion, clipped residual, tail damping và low-risk zones **lên prediction của nhóm**.
Không dùng CSV Monya/Dennis/Goodpjw hay prediction cộng đồng. Không gọi LLM/tải weights/train lại base models.

Add Input **competition S6E11 + output V4 COMPLETE của bạn**. Có thể thêm output FULL COMPLETE của LONG/Tabular Lab; chỉ bank khớp roles/IDs mới được dùng.
CPU đủ. Giữ logistic_rank V4 làm mốc; nếu correction không qua gate thì main giữ nguyên xác suất anchor, challenger vẫn xuất riêng.

FIT labels → học/freeze vùng rủi ro thấp → nested SELECT search → freeze correction → báo AUDIT → áp vào test riêng của nhóm.
Chưa có public AUC mới. Historical development/AUDIT đã thích nghi; nested correction không phải CV độc lập của toàn bộ lịch sử model.
''')
code('''from pathlib import Path
import importlib.metadata, json, os, subprocess, sys, traceback
INPUT_ROOT=Path("/kaggle/input")
OUT=Path("/kaggle/working/own_rank_v8")
CODE_DIR=Path("/kaggle/working/own_rank_code")
COMPETITION_ROOT=None
V4_ROOT=None
EXTRA_BANK_ROOTS=[]  # optional explicit own LONG/Tabular folders
INCLUDE_LONG=True
INCLUDE_TABULAR=True
INSTALL_DEPENDENCIES=True
RESUME_FROM=None  # same own-rank release/config/inputs; never public/V7 output
OUT.mkdir(parents=True,exist_ok=True);(OUT/"logs").mkdir(exist_ok=True)
try:
    if INSTALL_DEPENDENCIES:
        from packaging.requirements import Requirement
        requirements={"numpy":"numpy>=1.26,<3","pandas":"pandas>=2.1,<4","scipy":"scipy>=1.11,<2","scikit-learn":"scikit-learn>=1.6,<2"}
        missing=[]
        for name,spec in requirements.items():
            try:version=importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:version=None
            if version is None or version not in Requirement(spec).specifier:missing.append(spec)
        if missing:
            with (OUT/"logs/setup.log").open("a",encoding="utf-8") as stream:
                subprocess.run([sys.executable,"-m","pip","install","--no-cache-dir",*missing],stdout=stream,stderr=subprocess.STDOUT,check=True)
    CODE_DIR.mkdir(parents=True,exist_ok=True)
    for package in ["s6e11_rank_v7","s6e11_own_rank"]:(CODE_DIR/package).mkdir(exist_ok=True)
except Exception:
    error=traceback.format_exc();(OUT/"last_error.txt").write_text(error,encoding="utf-8")
    (OUT/"status.json").write_text(json.dumps(dict(status="ERROR",phase="setup",traceback=error),indent=2))
    raise
print("Own-only mode: no public prediction CSVs or model APIs.")
''')
md('''## Engine

Views: từng model, family consensus và family-balanced rank consensus.
Search: rank mix/ngoại suy, correction dấu ±, clipping90/95/99%, tails, none/soft/hard zones, tối đa2bước correction.
Chọn hướng trong training side của mỗi SELECT fold. Ngưỡng vùng rủi ro thấp chỉ học từ FIT labels.
''')
shared=['__init__.py','recipes.py','zones.py','debug.py']
paths=[root/'src/s6e11_rank_v7'/n for n in shared]+sorted((root/'src/s6e11_own_rank').glob('*.py'))
for p in paths:
    name=p.relative_to(root/'src').as_posix();source=p.read_text(encoding='utf-8');modules[name]=hashlib.sha256(source.encode()).hexdigest()
    code('%%writefile /kaggle/working/own_rank_code/'+name+'\n'+source)
code('''if str(CODE_DIR) not in sys.path:sys.path.insert(0,str(CODE_DIR))
from s6e11_own_rank.run import defaults,run
cfg=defaults()
cfg.update(input_root=str(INPUT_ROOT),out=str(OUT),competition_root=str(COMPETITION_ROOT) if COMPETITION_ROOT else None,
    v4_root=str(V4_ROOT) if V4_ROOT else None,extra_roots=[str(p) for p in EXTRA_BANK_ROOTS],
    include_long=INCLUDE_LONG,include_tabular=INCLUDE_TABULAR,resume_from=str(RESUME_FROM) if RESUME_FROM else None)
# Five outer folds, search sample25K, two correction stages.
# Change these only before a NEW run; keep config unchanged for resume.
print(json.dumps(cfg,indent=2))
frozen=run(cfg)
print(json.dumps({k:v for k,v in frozen.items() if k not in ["recipe","challenger"]},indent=2))
''')
md('''## Kết quả và debug

- `submission.csv`: correction qua gate; nếu chưa đủ evidence thì giữ **nguyên xác suất anchor V4**.
- `submission_challenger.csv`: candidate tốt nhất trên SELECT; có thể chưa qua gate. `submission_anchor.csv`: đối chứng.
- `submission_fit_zones_only.csv`: thử riêng learned zones; chưa có public score mới.
- `selection_frozen.json`, `nested_select_report.json`, `evaluation.json`: recipe, delta từng fold, AUDIT sau freeze.
- `frozen_fit_zones.json`, `zone_audit.json`: ngưỡng học FIT và fraud thực tế từng role; không giả định test zero fraud.
- `input_manifest.json`: bank đã thêm/bỏ, lý do role mismatch/smoke/missing test. Không dùng bank chỉ có test CSV.
- `logs/runtime.log`, `logs/events.jsonl`, `status.json`, `last_error.txt`, `debug_bundle.zip`: debug nhỏ gọn, không zip hàng loạt prediction/model.

Nếu lỗi, gửi **debug_bundle.zip**, không chỉ AssertionError cuối notebook. Setup lỗi ghi logs/setup.log và last_error.txt.
Rerun giữ nguyên config/input để reuse outer-fold checkpoints. Nếu phiên mất, thêm toàn own_rank_v8 output rồi đặt RESUME_FROM.
Source/data/config đổi thì dùng OUT mới. Không cần dataset s6e11-v7-pinned-inputs. Internet tắt được khi package đã đủ.
''')
code('''import pandas as pd
print((OUT/"status.json").read_text())
print((OUT/"evaluation.json").read_text())
print("Main:",OUT/"submission.csv")
print("Debug bundle:",OUT/"debug_bundle.zip")
display(pd.DataFrame(json.loads((OUT/"submission_manifest.json").read_text())["files"]))
''')
for j,c in enumerate(cells):c['id']=f'own-rank-{j:03d}'
nb=dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),
    language_info=dict(name='python',version='3.13'),kaggle=dict(isGpuEnabled=False,isInternetEnabled=False)))
p=root/'notebooks/v8_own_rank_fusion_logged.ipynb';p.write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n',encoding='utf-8',newline='\n')
report=root/'reports/own_rank';report.mkdir(exist_ok=True)
(report/'source_manifest.json').write_text(json.dumps(dict(revision='own-rank-1.0',modules=modules,notebook_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
    external_prediction_files=False,runtime_LLM=False,network_client=False),indent=2)+'\n',encoding='utf-8',newline='\n')
print('Built own-only',len(cells),'cells,',len(modules),'modules')

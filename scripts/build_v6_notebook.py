"""Build a self-contained, no-LLM Kaggle notebook; CPU-first by default."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
cells=[]
def md(s):cells.append(dict(cell_type='markdown',metadata={},source=s.splitlines(keepends=True)))
def code(s):cells.append(dict(cell_type='code',metadata={},source=s.splitlines(keepends=True),outputs=[],execution_count=None))

md('''# S6E11 V6 — encoded residual ensemble, không LLM

**Mặc định không train neural.** Giữ anchor V4 public 0.95146, thử canonical numeric/digit keys,
pooled empirical Bayes, GLM nhiều smoothing/seed, residual LightGBM/XGBoost/CatBoost,
và Explainable Boosting Machine (GAM + pair interactions). Chọn blend bằng meta CV, không theo public score.

Mục tiêu 0.9555–0.956 là mục tiêu chưa đạt/chưa bảo đảm. Điểm V5 đã xác nhận không cải thiện;
V6 sửa nguyên nhân và thêm họ model khác, không xem một smoke test là bằng chứng tăng public AUC.

**Add Input:** competition `playground-series-s6e11` + **output V4 COMPLETE của nhóm**.
V5 output không bắt buộc. Import notebook này, giữ `MODE="FULL"`, `NEURAL=False`, Save & Run All.
Default CPU là đủ; chọn CPU để giữ quota GPU. Internet chỉ cần nếu thiếu package pip.
Nếu muốn thử thêm TabM chính thức + numeric CNN, bật `NEURAL=True`, chọn **GPU T4 ×2**.
Hai nhánh đó được khởi tạo từ GLM offset, chỉ refit khi thắng GLM trên INNER; toàn bộ trọng số train từ đầu.

Không API LLM, không pretrained language weights, không language tokenizer, không public prediction pool.
''')
code('''from pathlib import Path
import csv, importlib.util, json, os, subprocess, sys

MODE = "FULL"
NEURAL = False                # Main path: GLM + GBDT + EBM, không phụ thuộc neural.
SESSION_HOURS = 10.5
TOTAL_HOURS = 26.0             # Trần wall time qua các phiên; không phải cam kết hoàn tất.
INPUT_ROOT = Path("/kaggle/input")
OUT = Path("/kaggle/working/v6_run")
CODE_DIR = Path("/kaggle/working/v6_code")
COMPETITION_ROOT = None
BASELINE_ROOT = None
RESUME_FROM = None             # Tự tìm khi Add Input đúng một output V6; hoặc điền Path.
assert MODE in ["FULL", "SMOKE"]
(CODE_DIR / "s6e11_v6").mkdir(parents=True, exist_ok=True)

requirements = {"numpy":"numpy>=1.26,<3", "pandas":"pandas>=2.1,<4",
 "sklearn":"scikit-learn>=1.6,<2", "scipy":"scipy>=1.11,<2", "joblib":"joblib>=1.3",
 "threadpoolctl":"threadpoolctl>=3", "optuna":"optuna>=4.5,<6",
 "lightgbm":"lightgbm>=4.6,<5", "xgboost":"xgboost>=2.1,<4", "catboost":"catboost>=1.2.8,<2",
 "interpret":"interpret-core==0.7.8"}
missing=[spec for module,spec in requirements.items() if importlib.util.find_spec(module) is None]
if NEURAL:
    requirements["tabm"]="tabm==0.0.3"
    if importlib.util.find_spec("tabm") is None: missing.append(requirements["tabm"])
if missing:
    subprocess.run([sys.executable,"-m","pip","install","--disable-pip-version-check",*missing],check=True)
if NEURAL:
    import torch
    print("Torch",torch.__version__,"GPUs",torch.cuda.device_count())
    if MODE == "FULL": assert torch.cuda.device_count() >= 2, "Select GPU T4 x2"
print("Mode",MODE,"Neural",NEURAL)
''')
md('''## Source nhúng

Không cần GitHub token hoặc Kaggle API key. Giữ nguyên notebook, config, input và package versions khi resume.
''')
hashes={}
for path in sorted((ROOT/'src/s6e11_v6').glob('*.py')):
    s=path.read_text(encoding='utf-8-sig')
    hashes[path.name]=hashlib.sha256(s.encode()).hexdigest()
    code('%%writefile /kaggle/working/v6_code/s6e11_v6/'+path.name+'\n'+s)
md('''## Input và resume

Cần V4 `oof_fit_v4.csv`, `select_predictions.csv`, `audit_predictions.csv`,
`submission_logistic_rank.csv`. Các `submission_v3_*.csv`, `submission_v4_*.csv` được dùng thêm nếu có,
để giữ từng thành phần V4 trong bank thay vì chỉ giữ một prediction tổng.
Anchor development lấy đúng **a0.5|logistic_rank**.

PAUSED: Add Input **toàn bộ v6_run output** của phiên trước, giữ competition và V4 ban đầu, chạy lại cùng notebook.
Nếu có nhiều output V6, đặt `RESUME_FROM` đúng thư mục chứa contract.json của phiên mới nhất.
Không attach debug ZIP thay cho checkpoint. Không đổi NEURAL/config giữa chừng.
''')
code('''if COMPETITION_ROOT is None:
    candidates=[]
    for path in INPUT_ROOT.rglob("train.csv"):
        with path.open(encoding="utf-8-sig",newline="") as f: columns=next(csv.reader(f))
        if len(columns)==26 and "is_fraud" in columns and "amount_usd" in columns:
            if (path.parent/"test.csv").exists() and (path.parent/"sample_submission.csv").exists():
                candidates.append(path.parent)
    assert len(candidates)==1, f"Set COMPETITION_ROOT explicitly: {candidates}"
    COMPETITION_ROOT=candidates[0]
if BASELINE_ROOT is None and MODE=="FULL":
    candidates=sorted({p.parent for p in INPUT_ROOT.rglob("oof_fit_v4.csv")})
    assert len(candidates)==1, f"Add V4 output or set BASELINE_ROOT: {candidates}"
    BASELINE_ROOT=candidates[0]
if RESUME_FROM is None:
    candidates=[]
    for p in INPUT_ROOT.rglob("contract.json"):
        d=json.loads(p.read_text())
        if "ebm_trials" in d.get("config",{}): candidates.append(p.parent)
    assert len(candidates)<=1, f"Set RESUME_FROM explicitly: {candidates}"
    if candidates: RESUME_FROM=candidates[0]
print("Competition",COMPETITION_ROOT,"V4",BASELINE_ROOT,"Resume",RESUME_FROM)
''')
code('''env=dict(os.environ)
env["PYTHONPATH"]=str(CODE_DIR)+os.pathsep+env.get("PYTHONPATH","")
cmd=[sys.executable,"-u","-m","s6e11_v6.run","--input-root",str(INPUT_ROOT),
     "--competition-root",str(COMPETITION_ROOT),"--out",str(OUT),
     "--session-hours",str(SESSION_HOURS),"--total-hours",str(TOTAL_HOURS)]
if BASELINE_ROOT is not None: cmd += ["--baseline-root",str(BASELINE_ROOT)]
if RESUME_FROM is not None: cmd += ["--resume-from",str(RESUME_FROM)]
if NEURAL: cmd += ["--neural"]
if MODE=="SMOKE": cmd += ["--smoke","--cpu-ok"]
result=subprocess.run(cmd,env=env)
status=json.loads((OUT/"status.json").read_text())
print(json.dumps(status,ensure_ascii=False,indent=2))
assert result.returncode in [0,75], "ERROR: read status.json and logs/"
''')
md('''## File cần xem

- `submission.csv`: chỉ thăng hạng challenger khi SELECT CV tăng ít nhất 0.00015, CI90 delta > 0,
  và thắng ít nhất 4/5 meta folds. Nếu không, main giữ nguyên anchor; `accepted=false` nói rõ điều đó.
- `submission_challenger.csv`: ứng viên tốt nhất từ SELECT CV, chưa chắc tốt hơn public/private.
- `submission_anchor.csv`: đối chứng V4. Các file `submission_v6_*.csv`: ablation model riêng.
- `chosen_encoding.json`, `design/tuning.json`, từng họ `chosen.json`, `trials.json`/Optuna DB.
- `component_select_metrics.csv`, `select_correlations.csv`, `frozen_selection.json`, `audit_report.json`.

Inner FIT chọn encoding/hyperparameters/rounds. SELECT meta CV chọn blend, rồi fit meta trên toàn SELECT.
Sau khi đóng băng mới tính AUDIT. AUDIT đã được xem trong V3–V5 và debug, không phải test độc lập mới.
Bootstrap sau search cũng chỉ là bằng chứng nội bộ có điều kiện, không bảo đảm private/public improvement.

Neural optional ghi best checkpoint từ epoch 1, kể cả khi chưa tới số epoch tối thiểu để dừng.
Nếu không vượt GLM ở INNER thì bỏ refit neural. Main path vẫn hoàn tất mà không cần neural.
''')
code('''if status["status"]=="COMPLETE":
    import pandas as pd
    print((OUT/"audit_report.json").read_text())
    display(pd.read_csv(OUT/"component_select_metrics.csv").sort_values("select_auc",ascending=False))
    print("Main",OUT/"submission.csv","Challenger",OUT/"submission_challenger.csv")
else:
    print("Chưa COMPLETE. Giữ toàn bộ output để resume; không coi anchor cũ là kết quả cải thiện mới.")
''')
for i,c in enumerate(cells):c['id']=f'v6-{i:03d}'
nb=dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),
 language_info=dict(name='python',version='3.12'),kaggle=dict(isGpuEnabled=False,isInternetEnabled=True)))
target=ROOT/'notebooks/v6_encoded_residual_no_llm.ipynb'
target.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8',newline='\n')
dump=dict(module_sha256=hashes,notebook_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),no_llm=True,neural_default=False)
(ROOT/'reports/v6').mkdir(exist_ok=True)
(ROOT/'reports/v6/source_manifest.json').write_text(json.dumps(dump,indent=2)+'\n',newline='\n')
print('Built V6',len(cells),'cells;',len(hashes),'modules')

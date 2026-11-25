"""Self-contained V6.2 notebook from the controlled research pipeline."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];cells=[]
def md(s):cells.append(dict(cell_type='markdown',metadata={},source=s.splitlines(keepends=True)))
def code(s):cells.append(dict(cell_type='code',metadata={},source=s.splitlines(keepends=True),outputs=[],execution_count=None))

md('''# S6E11 V6 — revision 6.2, theo research plan

**CPU-first, không neural, không LLM.** Giữ anchor V4 public 0.95146; chưa có public score V6.2.
Mục tiêu 0.9555–0.956 là mục tiêu kiểm chứng, không phải điểm được bảo đảm.

Pipeline: raw/lineage/drift → fixed/scaled crossfit encoding → genuine OOF GLM margin →
controlled screening (native CatBoost, class weights, negative bagging/IPW/hard negatives, residual vs standalone) →
shortlist ≤2 families + HPO → nested confirmation **trong FIT** → full refit chỉ model đủ điều kiện →
nested meta family/weight selection + crossfit calibration → freeze → reused AUDIT → submissions.

Không train lại mọi nhánh chỉ để tăng trial count. EBM/focal/SMOTE/neural chưa có bằng chứng ưu tiên trong release này;
các nhánh nghiên cứu được giữ/bỏ có report rõ. Confirmation không đưa cached V4 vào CV mới.

**Chạy:** Add Input competition S6E11 + **output V4 COMPLETE của nhóm**, chọn CPU, giữ `MODE="FULL"`, Save & Run All.
Internet chỉ cần nếu thiếu package. Không cần Github/Kaggle API key. V5/V6 output cũ không bắt buộc.
Session 10.5h, tổng 26h là trần wall time qua resume, chưa phải benchmark full Kaggle.
''')
code('''from pathlib import Path
import csv, importlib.util, json, os, subprocess, sys

MODE = "FULL"
SESSION_HOURS = 10.5
TOTAL_HOURS = 26.0
INPUT_ROOT = Path("/kaggle/input")
OUT = Path("/kaggle/working/v6r2_run")
CODE_DIR = Path("/kaggle/working/v6r2_code")
COMPETITION_ROOT = None
BASELINE_ROOT = None
RESUME_FROM = None
assert MODE in ["FULL", "SMOKE"]
(CODE_DIR / "s6e11_v6").mkdir(parents=True, exist_ok=True)
requirements = {"numpy":"numpy>=1.26,<3", "pandas":"pandas>=2.1,<4",
 "sklearn":"scikit-learn>=1.6,<2", "scipy":"scipy>=1.11,<2", "joblib":"joblib>=1.3",
 "threadpoolctl":"threadpoolctl>=3", "optuna":"optuna>=4.5,<6",
 "lightgbm":"lightgbm>=4.6,<5", "xgboost":"xgboost>=2.1,<4", "catboost":"catboost>=1.2.8,<2"}
missing=[spec for module,spec in requirements.items() if importlib.util.find_spec(module) is None]
if missing:
    subprocess.run([sys.executable,"-m","pip","install","--disable-pip-version-check",*missing],check=True)
print("V6 revision 6.2",MODE,"CPU tabular only")
''')
md('''## Mã nhúng, không phụ thuộc repo khi chạy

Default FULL: 6 encoding controls; GLM margin 3-fold genuine crossfit; tối đa 13 screening recipes trong 60 phút;
2 họ shortlist, mỗi họ tối đa 16 HPO trials hoặc 30 phút. Tối đa 5000 boosting rounds với early stopping trên INNER.
Confirmation 3 folds **chỉ trên FIT**, chọn lại encoding/HPO (4 trials) bên trong outer train.
Các model qua gate refit 2 seeds; nhánh sampling có 3 negative bags/seed. Native CatBoost giữ categorical gốc.
Soft caps kiểm giữa fits; một CPU fit có thể vượt mốc mềm, interrupted trial cần chạy lại.
''')
hashes={}
excluded={'neural.py','models.py','ebm.py'}
for path in sorted((ROOT/'src/s6e11_v6').glob('*.py')):
    if path.name in excluded:continue
    source=path.read_text(encoding='utf-8-sig');hashes[path.name]=hashlib.sha256(source.encode()).hexdigest()
    code('%%writefile /kaggle/working/v6r2_code/s6e11_v6/'+path.name+'\n'+source)
md('''## Input và resume

V4 input cần `oof_fit_v4.csv`, `select_predictions.csv`, `audit_predictions.csv`, `submission_logistic_rank.csv`.
Các submission component V4 nếu có sẽ vào bank với đúng roles, không vào confirmation folds mới.
Anchor development đúng **a0.5|logistic_rank**.

PAUSED: Save output, Add Input **toàn bộ v6r2_run** của phiên trước cùng competition + V4, chạy lại cùng notebook.
Chỉ resume output revision **6.2**; V6 initial không tương thích source/config. Nếu nhiều phiên cũ, đặt RESUME_FROM.
Giữ versions/source/inputs; runtime contract đổi thì dùng đúng notebook cũ hoặc run directory mới.
''')
code('''if COMPETITION_ROOT is None:
    candidates=[]
    for path in INPUT_ROOT.rglob("train.csv"):
        with path.open(encoding="utf-8-sig",newline="") as f: columns=next(csv.reader(f))
        if len(columns)==26 and "is_fraud" in columns and "amount_usd" in columns:
            if (path.parent/"test.csv").exists() and (path.parent/"sample_submission.csv").exists(): candidates.append(path.parent)
    assert len(candidates)==1, f"Set COMPETITION_ROOT explicitly: {candidates}"
    COMPETITION_ROOT=candidates[0]
if BASELINE_ROOT is None and MODE=="FULL":
    candidates=sorted({p.parent for p in INPUT_ROOT.rglob("oof_fit_v4.csv")})
    assert len(candidates)==1, f"Add V4 output or set BASELINE_ROOT: {candidates}"
    BASELINE_ROOT=candidates[0]
if RESUME_FROM is None:
    candidates=[p.parent for p in INPUT_ROOT.rglob("contract.json")
                if json.loads(p.read_text()).get("config",{}).get("revision")=="6.2"]
    assert len(candidates)<=1, f"Set RESUME_FROM explicitly: {candidates}"
    if candidates:RESUME_FROM=candidates[0]
print("Competition",COMPETITION_ROOT,"V4",BASELINE_ROOT,"Resume",RESUME_FROM)
''')
code('''env=dict(os.environ)
env["PYTHONPATH"]=str(CODE_DIR)+os.pathsep+env.get("PYTHONPATH","")
cmd=[sys.executable,"-u","-m","s6e11_v6.run","--input-root",str(INPUT_ROOT),
     "--competition-root",str(COMPETITION_ROOT),"--out",str(OUT),
     "--session-hours",str(SESSION_HOURS),"--total-hours",str(TOTAL_HOURS)]
if BASELINE_ROOT is not None:cmd += ["--baseline-root",str(BASELINE_ROOT)]
if RESUME_FROM is not None:cmd += ["--resume-from",str(RESUME_FROM)]
if MODE=="SMOKE":cmd += ["--smoke"]
result=subprocess.run(cmd,env=env)
status=json.loads((OUT/"status.json").read_text())
print(json.dumps(status,ensure_ascii=False,indent=2))
assert result.returncode in [0,75], "ERROR: inspect status.json, research/, confirmation/"
''')
md('''## Đọc kết quả đúng

`COMPLETE` và `smoke=false` mới là full run. Smoke scores không nói được public AUC.
`research/screen.json`: controls đã chạy và calibration metrics; `research/shortlist.json`: đã chọn/bỏ vì sao.
`confirmation/report.json`: fresh per-fold refits trong FIT; recipe shortlist vẫn được phát triển trên dataset,
không gọi outer scores là pristine independent test. All-train Track-B chưa thực hiện trong release bounded này.
`final_candidates.json`: chỉ nhánh đủ điều kiện được full refit.

`frozen_selection.json`: outer meta folds đánh giá sau inner family/C/weight search; rank/scaler/tail thresholds không nhìn outer-valid;
monotone calibration học từ inner crossfit scores. Gate: delta AUC ≥0.00015, CI90 lower >0, tăng ít nhất 4/5 meta folds.
Ghi cả CI95. Bootstrap theo group khi có duplicates; dữ liệu/AUDIT lịch sử đã dùng nhiều vòng, nên evidence vẫn conditional.

`submission.csv` có thể giữ anchor nếu gate trượt; `accepted=false` nghĩa chưa thắng V4.
`submission_challenger.csv` là thử nghiệm, không tự gọi là model tốt hơn; `submission_anchor.csv` là đối chứng.
`component_select_metrics.csv`, `marginal_gain_diagnostics.csv`, `prediction_lineage.json`, `bank_deduplication.json` phục vụ debug.
Không dùng public score để search weights và không auto-submit.
''')
code('''if status["status"]=="COMPLETE":
    import pandas as pd
    print((OUT/"audit_report.json").read_text())
    display(pd.read_csv(OUT/"component_select_metrics.csv").sort_values("select_auc",ascending=False))
    print("Main",OUT/"submission.csv","Challenger",OUT/"submission_challenger.csv")
else:
    print("Giữ toàn bộ output để resume; đọc status.json và phase hiện tại.")
''')
for i,c in enumerate(cells):c['id']=f'v6r2-{i:03d}'
nb=dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),
    language_info=dict(name='python',version='3.12'),kaggle=dict(isGpuEnabled=False,isInternetEnabled=True)))
target=ROOT/'notebooks/v6_encoded_residual_no_llm.ipynb'
target.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8',newline='\n')
manifest=dict(revision='6.2',module_sha256=hashes,notebook_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
              no_llm=True,neural_default=False,neural_in_main=False)
(ROOT/'reports/v6/source_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',newline='\n')
print('Built V6 revision 6.2:',len(cells),'cells;',len(hashes),'modules')

"""Build the self-contained Kaggle notebook from the reviewed Python modules."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(source):
    cells.append(dict(cell_type='markdown', metadata={}, source=source.splitlines(keepends=True)))


def code(source):
    cells.append(dict(cell_type='code', metadata={}, source=source.splitlines(keepends=True),
                      outputs=[], execution_count=None))


md('''# S6E11 V5 — FULL T4 ×2, không LLM

Mục tiêu thử nghiệm: vượt anchor public **0.95146**, hướng tới **0.9555+**; chưa có public score V5.
Không LLM/API, không pretrained language model, không tokenizer ngôn ngữ, không tải dự đoán công khai để blend.
Chỉ competition data và output V4 của nhóm. Mạng tabular được khởi tạo và train toàn bộ trọng số từ đầu.

**Cách chạy:** Add Input competition `playground-series-s6e11` và output V4 COMPLETE của nhóm;
chọn **GPU T4 ×2**, Internet On nếu cần cài thư viện, giữ `MODE="FULL"`, Save & Run All.
Pipeline chạy tuning → crossfit/bagging → refit FIT/full train → ensemble → audit → submission.
Mỗi phiên dừng có lưu trạng thái trước 10.5 giờ; tổng ngân sách mặc định 28 giờ qua nhiều phiên.
Thời gian hoàn thành thực tế chưa benchmark trên T4; PAUSED cần resume, không phải COMPLETE.

GPU 0: residual tabular net / fast ensemble 1–8 members; GPU 1: periodic numeric embedding net.
Mỗi họ 40 trial, tối đa 100 epoch/trial, early stopping trong INNER FIT;
5 folds × 2 seeds và 2 refit cho mỗi stage FIT/full. CPU: 3 booster, tối đa 32 trial/họ hoặc 40 phút/họ, và GLM.
Đây là triển khai tùy chỉnh, không tự nhận là RealMLP hoặc TabM chính thức.
''')
code('''from pathlib import Path
import importlib.util, os, subprocess, sys

MODE = "FULL"                 # Chỉ đổi SMOKE khi kiểm tra code; SMOKE không dùng nộp bài.
SESSION_HOURS = 10.5
TOTAL_HOURS = 28.0
INPUT_ROOT = Path("/kaggle/input")
OUT = Path("/kaggle/working/v5_run")
COMPETITION_ROOT = None        # Tự phát hiện; có thể đặt Path đầy đủ nếu nhiều input.
BASELINE_ROOT = None           # Thư mục run V4 có oof_fit_v4.csv, select/audit_predictions.csv.
RESUME_FROM = None             # AUTO khi Add Input đúng một output V5 cũ; hoặc đặt Path cụ thể.
CODE_DIR = Path("/kaggle/working/v5_code")
(CODE_DIR / "s6e11_v5").mkdir(parents=True, exist_ok=True)

requirements = {"numpy": "numpy>=1.26,<3", "pandas": "pandas>=2.1,<4",
    "sklearn": "scikit-learn>=1.6,<2", "scipy": "scipy>=1.11,<2",
    "optuna": "optuna>=4.5,<6", "lightgbm": "lightgbm>=4.6,<5",
    "catboost": "catboost>=1.2.8,<2", "xgboost": "xgboost>=2.1,<4",
    "joblib": "joblib>=1.3", "threadpoolctl": "threadpoolctl>=3"}
missing = [spec for module, spec in requirements.items() if importlib.util.find_spec(module) is None]
if missing:
    subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", *missing], check=True)
import torch
print("Torch:", torch.__version__, "GPUs:", torch.cuda.device_count())
if MODE == "FULL":
    assert torch.cuda.device_count() >= 2, "Settings → Accelerator → GPU T4 x2"
assert MODE in ["FULL", "SMOKE"]
''')
md('''## Mã pipeline nhúng đầy đủ

Các cell dưới ghi source đi kèm notebook. Không cần clone repo, token GitHub hoặc Kaggle API key.
Giữ source và cấu hình khi resume; hash code, input, baseline, split và phiên bản thư viện phải khớp.
''')
hashes = {}
for path in sorted((ROOT / 'src/s6e11_v5').glob('*.py')):
    source = path.read_text(encoding='utf-8')
    hashes[path.name] = hashlib.sha256(source.encode()).hexdigest()
    code('%%writefile /kaggle/working/v5_code/s6e11_v5/' + path.name + '\n' + source)
md('''## Chọn input và resume

Anchor là `submission_logistic_rank.csv` V4, development column **a0.5|logistic_rank**.
Không dùng a1.0 để đại diện cho file public đó. V4 cũ chỉ dùng tokenizer để tạo feature, không train LLM;
V5 không import hoặc gọi tokenizer đó, chỉ tái dùng prediction của nhóm làm đối chứng.

Nếu PAUSED: Save output, Add Input toàn bộ output này vào notebook phiên mới,
giữ competition + V4, chạy cùng notebook. `RESUME_FROM` tự phát hiện khi có đúng một contract V5.
Nếu nhiều phiên cũ, đặt đúng thư mục chứa `contract.json` của phiên mới nhất.
Không chỉ attach debug ZIP; cần features, checkpoints, databases và predictions.
''')
code('''import csv, json

if COMPETITION_ROOT is None:
    candidates = []
    for path in INPUT_ROOT.rglob("train.csv"):
        with path.open(encoding="utf-8-sig", newline="") as f:
            columns = next(csv.reader(f))
        if len(columns) == 26 and "is_fraud" in columns and "amount_usd" in columns:
            if (path.parent / "test.csv").exists() and (path.parent / "sample_submission.csv").exists():
                candidates.append(path.parent)
    assert len(candidates) == 1, f"Set COMPETITION_ROOT explicitly: {candidates}"
    COMPETITION_ROOT = candidates[0]
if BASELINE_ROOT is None and MODE == "FULL":
    candidates = sorted({p.parent for p in INPUT_ROOT.rglob("oof_fit_v4.csv")})
    assert len(candidates) == 1, f"Add COMPLETE V4 output or set BASELINE_ROOT: {candidates}"
    BASELINE_ROOT = candidates[0]
if RESUME_FROM is None:
    candidates = [p.parent for p in INPUT_ROOT.rglob("contract.json")
                  if json.loads(p.read_text()).get("config", {}).get("no_llm") is True]
    assert len(candidates) <= 1, f"Set RESUME_FROM explicitly: {candidates}"
    if candidates:
        RESUME_FROM = candidates[0]
print("Competition:", COMPETITION_ROOT, "V4:", BASELINE_ROOT, "Resume:", RESUME_FROM)
''')
code('''env = dict(os.environ)
env["PYTHONPATH"] = str(CODE_DIR) + os.pathsep + env.get("PYTHONPATH", "")
cmd = [sys.executable, "-u", "-m", "s6e11_v5.run", "--input-root", str(INPUT_ROOT),
       "--competition-root", str(COMPETITION_ROOT), "--out", str(OUT),
       "--session-hours", str(SESSION_HOURS), "--total-hours", str(TOTAL_HOURS)]
if BASELINE_ROOT is not None:
    cmd += ["--baseline-root", str(BASELINE_ROOT)]
if RESUME_FROM is not None:
    cmd += ["--resume-from", str(RESUME_FROM)]
if MODE == "SMOKE":
    cmd += ["--smoke", "--cpu-ok"]
result = subprocess.run(cmd, env=env)
status = json.loads((OUT / "status.json").read_text())
print(json.dumps(status, indent=2, ensure_ascii=False))
assert result.returncode in [0, 75], "ERROR: inspect status.json and logs/*.log"
''')
md('''## Kết quả và file nộp

Chỉ dùng file khi `status.json` có `status=COMPLETE`, `smoke=false`.
`submission.csv` là chính sách được đóng băng từ SELECT; nếu ứng viên không thắng đối chứng,
pipeline giữ anchor thay vì tự nhận đã cải thiện. `submission_challenger.csv` là stack thử nghiệm.
`submission_anchor.csv` là đối chứng, các file component phục vụ ablation.

Tuning/epoch selection dùng INNER FIT. Ensemble dùng cross-validation trên SELECT rồi fit meta trên toàn SELECT.
Sau `frozen_selection.json` mới tính AUDIT. AUDIT đã dùng ở V3/V4, nên vẫn là kiểm tra nội bộ được tái dùng.
OOF neural được tạo sau tuning; không phải ước lượng nested CV hoàn toàn độc lập của cả quá trình HPO.
Public/private AUC chỉ biết sau submission thật, không suy ra từ smoke test.
''')
code('''if status["status"] == "COMPLETE":
    import pandas as pd
    print((OUT / "audit_report.json").read_text())
    display(pd.read_csv(OUT / "selection_metrics.csv").head(15))
    print("Main:", OUT / "submission.csv")
else:
    print("Chưa xuất kết quả hoàn chỉnh. Giữ toàn bộ output để resume; đọc logs/*.log.")
''')
notebook = dict(nbformat=4, nbformat_minor=5, cells=cells,
                metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                              language_info=dict(name='python', version='3.12'),
                              kaggle=dict(isGpuEnabled=True, isInternetEnabled=True, accelerator='nvidiaTeslaT4')))
for i, cell in enumerate(cells):
    cell['id'] = f'v5-{i:03d}'
target = ROOT / 'notebooks/v5_full_t4x2_no_llm.ipynb'
target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n', encoding='utf-8', newline='\n')
(ROOT / 'reports/v5').mkdir(exist_ok=True)
(ROOT / 'reports/v5/source_manifest.json').write_text(json.dumps(dict(module_sha256=hashes,
    notebook_sha256=hashlib.sha256(target.read_bytes()).hexdigest(), no_llm=True), indent=2) + '\n')
print(f'Built {target.name}: {len(cells)} cells; {len(hashes)} embedded source files')

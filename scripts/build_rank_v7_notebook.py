"""Self-contained pinned-input rank reproduction + isolated experiments."""
import hashlib,json,textwrap
from pathlib import Path
root=Path(__file__).resolve().parents[1];cells=[];modules={}
def md(s):cells.append(dict(cell_type='markdown',metadata={},source=s.splitlines(keepends=True)))
def code(s):cells.append(dict(cell_type='code',metadata={},source=s.splitlines(keepends=True),outputs=[],execution_count=None))
md('''# S6E11 V7 — Zero-Zones & Rank Fusion: exact reproduction first

Mathematical reimplementation with credit to **monya1, dennis6886, mzishran, daoviet, goodpjw2008, asteriospanoras** and upstream authors.
This notebook uses the exact publicly shared prediction CSVs, verified by SHA-256. It does **not** recreate all upstream base-model training.

Default main = **Dennis V52**, using **Monya V6**, not latest V8. Also exports Monya V8 and clipped AG–AC continuation separately.
New variants are explicitly **unscored experiments**, not automatic improvements. No need to train bigger models or use a GPU to reproduce these postprocessors.

**No runtime LLM call or LLM training.** Public input lineage nevertheless contains GPT/LM predictions and leaderboard-fitted directions.
This release must not be described as an entirely LLM-free lineage or independently CV-validated source model.
Source-reported scores are not newly verified scores from your account. Only Kaggle can score your submission.

Add Input original S6E11 competition. Internet On can download the pinned public inputs automatically without API keys.
Alternatively add the supplied pinned-input ZIP as a Kaggle Dataset and set DOWNLOAD_PUBLIC_INPUTS=False.
''')
code('''from pathlib import Path
import importlib.metadata, json, os, subprocess, sys
INPUT_ROOT = Path("/kaggle/input")
OUT = Path("/kaggle/working/rank_v7")
CODE_DIR = Path("/kaggle/working/rank_v7_code")
COMPETITION_ROOT = None
INSTALL_DEPENDENCIES = True
DOWNLOAD_PUBLIC_INPUTS = True  # public Kaggle CSV downloads only; no private credentials or prediction API
MAIN_RECIPE = "dennis_v52"  # dennis_v52, monya_v8, mz_continuation
EXPORT_VARIANTS = True
STRICT_REPRODUCTION = True
RUN_OWN_HELDOUT_TUNING = False
OWN_SELECT_FILE = None  # id,is_fraud,<base_column>,<alternative_column>
OWN_AUDIT_FILE = None   # same columns; excluded from tuning
OWN_TEST_FILE = None    # id,<base_column>,<alternative_column>, full test coverage
OWN_BASE_COLUMN = "tree"
OWN_ALTERNATIVE_COLUMN = "tabular"
OWN_DEEP_GRID = True

assert MAIN_RECIPE in ["dennis_v52","monya_v8","mz_continuation"]
if INSTALL_DEPENDENCIES:
    from packaging.requirements import Requirement
    requirements={"numpy":"numpy>=1.26,<3","pandas":"pandas>=2.1,<4","scipy":"scipy>=1.11,<2","requests":"requests>=2.31,<3"}
    if RUN_OWN_HELDOUT_TUNING:requirements["scikit-learn"]="scikit-learn>=1.6,<2"
    missing=[]
    for name,spec in requirements.items():
        try:version=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:version=None
        if version is None or version not in Requirement(spec).specifier:missing.append(spec)
    if missing:subprocess.run([sys.executable,"-m","pip","install","--no-cache-dir",*missing],check=True)
CODE_DIR.mkdir(parents=True,exist_ok=True);(CODE_DIR/"s6e11_rank_v7").mkdir(exist_ok=True)
OUT.mkdir(parents=True,exist_ok=True)
print("V7 rank reproduction. CPU is sufficient. Main:",MAIN_RECIPE)
''')
md('''## Embedded engine

Four zone rules are fixed to the published thresholds. Boolean encodings and sample IDs are checked explicitly.
All public prediction identities are pinned by content hash; no fallback to a similarly named or newer file.
Only published CSV artifacts are downloaded. No upstream notebook code is executed and no new public-score model is fitted.
''')
for p in sorted((root/'src/s6e11_rank_v7').glob('*.py')):
    name=p.relative_to(root/'src').as_posix();source=p.read_text(encoding='utf-8');modules[name]=hashlib.sha256(source.encode()).hexdigest()
    code('%%writefile /kaggle/working/rank_v7_code/'+name+'\n'+source)
md('''## Reproduce and verify

`submission.csv` stays the configured reproduced recipe. Reproduction checks compare ranks and exact CSV SHA-256 against the public output snapshots.
Monya V8 reads a Dennis file in its source but its final formula does not use it. Dennis V52 requires the historical Monya V6 file (hash4c0ac0...), so do not replace it with V8.
If an expected artifact has changed or cannot be found, the notebook stops rather than silently choosing another version.
''')
code('''if str(CODE_DIR) not in sys.path:sys.path.insert(0,str(CODE_DIR))
from s6e11_rank_v7.inputs import dump, competition
from s6e11_rank_v7.run import run
from s6e11_rank_v7.debug import logged, phase
COMPETITION_ROOT=competition(INPUT_ROOT,COMPETITION_ROOT)
cfg=dict(input_root=str(INPUT_ROOT),competition_root=str(COMPETITION_ROOT),out=str(OUT),
    download_public_inputs=DOWNLOAD_PUBLIC_INPUTS,main_recipe=MAIN_RECIPE,
    export_variants=EXPORT_VARIANTS,strict_reproduction=STRICT_REPRODUCTION)
dump(OUT/"config.json",cfg)
checks=run(cfg)
print(json.dumps(checks,indent=2))
''')
md('''## Optional: tune the same ideas on your own tree/tabular predictions

Disabled by default because the public frontier artifacts do not supply matching training-side predictions.
Provide three own banks with explicit ID/label/role provenance. Base/alternative columns must mean the same model streams in all three files.
Models producing SELECT/AUDIT predictions must exclude those roles from training and model selection. A submission test CSV alone cannot establish this.

Deep search varies direction size, clipping quantile, tail damping and zone enforcement; nested SELECT chooses inside training folds,
then freezes the final choice before reporting AUDIT. The fold-consistency gate can retain the base stream.
This is postprocessor tuning, not new gradient fine-tuning or base-model training. Public zone thresholds remain adaptively discovered rules.
The own-tuned CSV stays separate from the exact public reproduction.
''')
code('''if RUN_OWN_HELDOUT_TUNING:
    from s6e11_rank_v7.own_tuning import tune
    assert all(p is not None for p in [OWN_SELECT_FILE,OWN_AUDIT_FILE,OWN_TEST_FILE]),"Supply all three held-out/test banks"
    own=dict(out=str(OUT),select_file=str(OWN_SELECT_FILE),audit_file=str(OWN_AUDIT_FILE),test_file=str(OWN_TEST_FILE),
        base_column=OWN_BASE_COLUMN,alternative_column=OWN_ALTERNATIVE_COLUMN,deep=OWN_DEEP_GRID,outer_folds=5,minimum_delta=.0001)
    with logged(OUT/"own_tuning","V7 own held-out tuning",own):
        with phase("nested own-bank tuning"):
            frozen=tune(own,COMPETITION_ROOT)
    print(json.dumps(frozen,indent=2))
else:print("Own-bank tuning disabled. No unseen training predictions or public scores were fabricated.")
''')
md('''## Files to use

- `rank_v7/submission.csv`: reproduced configured main, default Dennis V52.
- `submission_monya_v8_reproduced.csv`, `submission_dennis_v52_reproduced.csv`, `submission_mz_continuation_reproduced.csv`: separate references.
- `experiments/`: changed rankings only; no claimed new AUC. Unchanged variants are diagnosed but not exported.
- `reproduction_checks.json`, `input_manifest.json`, `zone_audit.json`: exact identity and audit evidence.
- `logs/runtime.log`, `logs/events.jsonl`, `last_error.txt`, `status.json`, `debug_bundle.zip`: input identities and original errors. Send debug_bundle.zip for debugging.
- Optional `own_tuning/submission_own_tuned.csv`: gated SELECT-tuned postprocessing on your own banks; never overwrites reproduced main.

This is fast CPU postprocessing and small output, not a multi-hour GPU training notebook. No automatic submission.
Zero fraud observed in train is not proof of zero fraud in test. A 95% binomial upper bound is reported, conditional on fixed regions; discovery was adaptive.

References: [Monya](https://www.kaggle.com/code/monya1/s6e11-zero-fraud-zones-and-rank-extrapolation),
[Dennis](https://www.kaggle.com/code/dennis6886/s6e11-fraud-signal-rank-fusion-four-refinements),
[Goodpjw](https://www.kaggle.com/code/goodpjw2008/s6e11-board-model-realmlp-lb-0-95687),
[Mzishran](https://www.kaggle.com/code/mzishran/credit-card-fraud-a-clipped-rank-walkthrough).
''')
code('''import pandas as pd
display(pd.DataFrame.from_dict(checks,orient="index"))
print("Main file:",OUT/"submission.csv")
print("SHA:",json.loads((OUT/"submission_manifest.json").read_text())["main_sha256"])
print("Experiments:",OUT/"experiments")
''')
# Setup also records package-install output and errors, before the engine is imported.
setup=''.join(cells[1]['source'])
setup=setup.replace('if missing:subprocess.run([sys.executable,"-m","pip","install","--no-cache-dir",*missing],check=True)',
    'if missing:\n        with (_bootstrap_out/"logs/setup.log").open("a",encoding="utf-8") as stream:\n            subprocess.run([sys.executable,"-m","pip","install","--no-cache-dir",*missing],stdout=stream,stderr=subprocess.STDOUT,check=True)')
prefix='from pathlib import Path\nimport traceback,json\n_bootstrap_out=Path("/kaggle/working/rank_v7")\n_bootstrap_out.mkdir(parents=True,exist_ok=True)\n(_bootstrap_out/"logs").mkdir(exist_ok=True)\ntry:\n'
suffix='\nexcept Exception:\n    error=traceback.format_exc()\n    (_bootstrap_out/"last_error.txt").write_text(error,encoding="utf-8")\n    (_bootstrap_out/"status.json").write_text(json.dumps(dict(status="ERROR",phase="setup",traceback=error),indent=2))\n    raise\n'
cells[1]['source']=(prefix+textwrap.indent(setup,'    ')+suffix).splitlines(keepends=True)
for j,c in enumerate(cells):c['id']=f'rank-v7-{j:03d}'
nb=dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),
    language_info=dict(name='python',version='3.13'),kaggle=dict(isGpuEnabled=False,isInternetEnabled=True)))
target=root/'notebooks/v7_rank_reproduction_and_refinements.ipynb';target.write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n',encoding='utf-8',newline='\n')
report=root/'reports/rank_v7';report.mkdir(exist_ok=True)
(report/'source_manifest.json').write_text(json.dumps(dict(revision='rank-v7.0',modules=modules,
    notebook_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),runtime_LLM=False,upstream_LM_predictions=True),indent=2)+'\n',encoding='utf-8',newline='\n')
print('Built',len(cells),'cells,',len(modules),'modules')

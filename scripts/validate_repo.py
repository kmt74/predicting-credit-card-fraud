"""Validate preserved notebooks and the planning dependency graph."""
import ast, hashlib, json, re
from datetime import date
from pathlib import Path
root = Path(__file__).resolve().parents[1]
provenance = json.loads((root/'reports/provenance.json').read_text(encoding='utf-8'))
for entry in provenance['notebooks']:
    path = root/entry['path']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == entry['sha256'], path
    nb = json.loads(path.read_text(encoding='utf-8'))
    assert nb['nbformat'] == 4
    cells = [c for c in nb['cells'] if c['cell_type']=='code']
    assert len(cells) == entry['code_cells']
    for cell in cells:
        code = ''.join(cell['source'])
        python = '\n'.join('pass' if line.lstrip().startswith(('%','!')) else line for line in code.splitlines())
        ast.parse(python, filename=str(path))
        assert not cell.get('outputs') and cell.get('execution_count') is None, path
for path in (root/'scripts').glob('*.py'):
    ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
tasks = json.loads((root/'planning/tasks.json').read_text(encoding='utf-8'))
by_id = {t['id']: t for t in tasks}
assert len(by_id) == len(tasks) == 18
hours = dict.fromkeys(['A','B','C'],0)
daily = {}
for t in tasks:
    assert t['owner'] != t['reviewer'] and t['status']=='Todo'
    start, due = date.fromisoformat(t['start']), date.fromisoformat(t['due'])
    assert date(2026,11,24) <= start == due <= date(2026,11,29)
    assert t['day'] == (start - date(2026,11,24)).days + 1
    assert t['inputs'] and t['steps'] and t['deliverable'] and t['acceptance']
    hours[t['owner']] += t['effort_hours']
    daily_key = (t['owner'], t['day'])
    assert daily_key not in daily, daily_key
    daily[daily_key] = t['effort_hours']
    for dep in t['depends_on']:
        assert dep in by_id
        assert date.fromisoformat(by_id[dep]['due']) <= start, (t['id'],dep)
visiting, done = set(), set()
def visit(key):
    assert key not in visiting, 'Dependency cycle'
    if key in done: return
    visiting.add(key)
    for dep in by_id[key]['depends_on']: visit(dep)
    visiting.remove(key)
    done.add(key)
for key in by_id: visit(key)
assert hours == {'A':24,'B':24,'C':24}, hours
assert len(daily) == 18 and set(daily.values()) == {4}, daily
required_stages = {
    'ingestion', 'environment', 'validation', 'features', 'baseline_training',
    'evaluation_tools', 'feature_ablation', 'tuning', 'diversity', 'diagnostics',
    'oof_training', 'ensemble', 'audit', 'final_training_inference',
    'report', 'submission', 'reproducibility', 'handover',
}
assert {t['stage'] for t in tasks} == required_stages
for name in ['README.md','CONTRIBUTING.md','planning/SPRINT_6_DAYS.md',
             'planning/SPRINT_2_WEEKS.md','planning/YOUR_TASKS.md','docs/PIPELINE_END_TO_END.md','docs/TASK_GUIDE.md']:
    for target in re.findall(r'\]\(([^)]+)\)', (root/name).read_text(encoding='utf-8')):
        if not re.match(r'^(https?:|#)',target):
            assert ((root/name).parent/target.split('#')[0]).exists(), (name,target)
print(f'PASS: 4 original notebooks, syntax/clean cells/links; 18 tasks / 6 days / end-to-end stages; dependency DAG; hours={hours}.')
print('No full ML training or new Kaggle score was produced.')

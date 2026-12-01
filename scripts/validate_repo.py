"""Validate preserved notebooks and the planning dependency graph."""
import ast, csv, hashlib, json, re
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
for path in (root/'scripts').rglob('*.py'):
    ast.parse(path.read_text(encoding='utf-8'), filename=str(path))

# Dependency includes are relative to their containing requirements file.
for path in (root/'requirements').glob('*.txt'):
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.startswith('-r '):
            include=(path.parent/line[3:].strip()).resolve()
            assert include.is_file() and (root/'requirements').resolve() in include.parents,(path,include)
for path in (root/'.github/workflows').glob('*.yml'):
    for dependency in re.findall(r'(?<!\S)-r\s+([^\s\x27\x22]+)',path.read_text(encoding='utf-8')):
        assert (root/dependency).is_file(),(path,dependency)
tasks = json.loads((root/'planning/sprint_6_days/tasks.json').read_text(encoding='utf-8'))
by_id = {t['id']: t for t in tasks}
assert len(by_id) == len(tasks) == 12
hours = dict.fromkeys(['A','B','C'],0)
counts = dict.fromkeys(hours,0)
for t in tasks:
    assert t['owner'] != t['reviewer'] and t['status'] in {'Todo','In Progress','Blocked','Done'}
    start, due = date.fromisoformat(t['start']), date.fromisoformat(t['due'])
    assert date(2026,11,24) <= start <= due <= date(2026,11,29)
    assert t['start_day'] == (start - date(2026,11,24)).days + 1
    assert t['end_day'] == (due - date(2026,11,24)).days + 1
    assert t['inputs'] and t['steps'] and t['deliverable'] and t['acceptance']
    hours[t['owner']] += t['effort_hours']
    counts[t['owner']] += 1
    assert t['question'] and len(t['summary']) <= 120
    for dep in t['depends_on']:
        assert dep in by_id
        # Preparation may overlap; prerequisite results must exist by completion.
        assert date.fromisoformat(by_id[dep]['due']) <= due, (t['id'],dep)
visiting, done = set(), set()
def visit(key):
    assert key not in visiting, 'Dependency cycle'
    if key in done: return
    visiting.add(key)
    for dep in by_id[key]['depends_on']: visit(dep)
    visiting.remove(key)
    done.add(key)
for key in by_id: visit(key)
assert hours == {'A':18,'B':18,'C':18}, hours
assert counts == {'A':4,'B':4,'C':4}, counts
research = [t for t in tasks if t['kind']=='research']
assert {t['owner'] for t in research}=={'A','B','C'} and len(research)==3
assert all(t['sources'] and t['effort_hours']==4 and 'proof_of_concept' in t['topics'] for t in research)
for experiment,research_id in [('T04','R01'),('T05','R02'),('T06','R03')]:
    assert research_id in by_id[experiment]['depends_on']
required_topics = {'baseline','feature_engineering','hyperparameter_tuning',
    'oof_training','ensemble_research','blending','stacking','robustness',
    'final_training','inference','submission'}
assert required_topics <= {topic for t in tasks for topic in t['topics']}
rows = list(csv.DictReader((root/'planning/sprint_6_days/COREACH_TASKS_6_DAYS.csv').open(encoding='utf-8-sig',newline='')))
assert len(rows) == len(tasks)
guide = (root/'planning/sprint_6_days/TASK_GUIDE.md').read_text(encoding='utf-8')
for row,t in zip(rows,tasks):
    assert row['ID']==t['id'] and row['Description']==t['description']
    assert row['Deadline']==t['deadline_local'] and row['Hours']==str(t['effort_hours'])
    assert row['Lead assignee']==t['owner_name']+' (@'+t['owner_username']+')'
    assert '<a id="'+t['id'].lower()+'"></a>' in guide
for name in ['README.md','docs/development/CONTRIBUTING.md','planning/sprint_6_days/SPRINT_6_DAYS.md',
             'planning/sprint_6_days/YOUR_TASKS.md','docs/development/PIPELINE_END_TO_END.md','planning/sprint_6_days/TASK_GUIDE.md']:
    for target in re.findall(r'\]\(([^)]+)\)', (root/name).read_text(encoding='utf-8')):
        if not re.match(r'^(https?:|#)',target):
            assert ((root/name).parent/target.split('#')[0]).exists(), (name,target)
print(f'PASS: 4 original notebooks, syntax/links; CSV + 3 research/POC and 9 experiment tasks / 6 days; dependency DAG; hours={hours}.')
print('No full ML training or new Kaggle score was produced.')
from validate_catalog import main as validate_catalog
validate_catalog()

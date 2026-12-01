"""Check metric provenance, notebook coverage and all repository Markdown links."""
import csv,json,math,re
from pathlib import Path
from urllib.parse import unquote,urlsplit
from build_experiment_index import render

ROOT=Path(__file__).resolve().parents[1]


def local_file(root,name):
    p=(root/name).resolve()
    assert root.resolve() in p.parents and p.is_file(),f'Missing/unsafe evidence path: {name}'
    return p


def json_pointer(value,path):
    assert path.startswith('/'),'Expected JSON pointer'
    for part in path[1:].split('/'):
        part=part.replace('~1','/').replace('~0','~')
        value=value[int(part)] if isinstance(value,list) else value[part]
    return value


def validate_registry(root,data=None):
    root=Path(root)
    if data is None:data=json.loads((root/'reports/experiments/registry.json').read_text(encoding='utf-8'))
    assert data['schema_version']==1 and re.fullmatch(r'\d{4}-\d{2}-\d{2}',data['reviewed_as_of'])
    entries=data['versions'];ids=[v['id'] for v in entries]
    assert len(ids)==len(set(ids)),'Duplicate experiment ID'
    assert data['active_version'] in ids
    assert data['branch_workflow']==dict(work_branch='kmt',integration_branch='main')
    metrics=0;notebooks=set()
    for v in entries:
        for key in ['id','title','status','category','result']:assert isinstance(v[key],str) and v[key],key
        for key in ['inputs','features','models','ensemble','limitations','evidence']:assert isinstance(v[key],list) and v[key],(v['id'],key)
        for key in ['trains_new_base_models','uses_public_predictions','uses_pretrained_tabular','uses_language_tokenizer']:assert type(v[key]) is bool
        if v['notebook']:
            local_file(root,v['notebook']);notebooks.add(v['notebook'])
        else:assert re.fullmatch(r'[a-f0-9]{40}',v['source_ref'] or ''),'Historical source must have a git ref'
        for path in v['evidence']:local_file(root,path)
        if v['category']=='public_reproduction':
            assert v['uses_public_predictions'] and not v['trains_new_base_models'],'Reproduction mislabeled as own training'
        if v['status'] in {'current_validated_pending_full','pending_full_results'}:
            assert not any(m['scope']=='public' for m in v['metrics']),'Pending full release cannot claim public score'
        for m in v['metrics']:
            assert m['metric']=='roc_auc' and m['scope'] in {'hpo_validation','select','audit','public'}
            assert type(m['value']) in (int,float) and math.isfinite(m['value']) and 0<=m['value']<=1
            assert m['variant'] and m['provenance_kind']
            if m['scope']=='public':assert m['provenance_kind'] in {'user_screenshot','kaggle_api'},'Public source kind missing'
            p=local_file(root,m['source']['path'])
            if p.suffix=='.csv':
                selector=m['source']['row_key']
                assert selector,'CSV evidence needs a row key'
                with p.open(encoding='utf-8-sig',newline='') as stream:
                    matches=[r for r in csv.DictReader(stream) if all(r.get(k)==v for k,v in selector.items())]
                assert len(matches)==1,f'CSV evidence must identify exactly one row: {m["source"]}'
                actual=float(matches[0][m['source']['column']])
            else:
                raw=json.loads(p.read_text(encoding='utf-8'))
                actual=json_pointer(raw,m['source']['json_pointer'])
            assert type(actual) in (int,float) and abs(actual-m['value'])<1e-12,f'Metric value disagrees with evidence: {v["id"]}/{m["variant"]}'
            metrics+=1
    actual={p.relative_to(root).as_posix() for p in (root/'notebooks').rglob('*.ipynb') if '.ipynb_checkpoints' not in p.parts}
    assert notebooks==actual,f'Notebook coverage mismatch: {actual^notebooks}'
    active=next(v for v in entries if v['id']==data['active_version'])
    assert active['category']=='own_training' and active['trains_new_base_models']
    assert not active['uses_public_predictions'] and not active['uses_language_tokenizer']
    return dict(versions=len(entries),metrics=metrics,notebooks=len(actual))


def validate_markdown(root):
    root=Path(root).resolve();count=0;links=0
    for p in root.rglob('*.md'):
        if '.git' in p.parts:continue
        count+=1
        for raw in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)',p.read_text(encoding='utf-8-sig')):
            target=raw.strip().split(' "')[0].strip('<>')
            if not target or target.startswith('#') or urlsplit(target).scheme:continue
            resolved=(p.parent/unquote(target.split('#')[0])).resolve()
            assert (resolved==root or root in resolved.parents) and resolved.exists(),f'Broken local Markdown link: {p.relative_to(root)} -> {target}'
            links+=1
    return dict(markdown_files=count,local_links=links)


def main():
    data=json.loads((ROOT/'reports/experiments/registry.json').read_text(encoding='utf-8'))
    counts=validate_registry(ROOT,data);counts.update(validate_markdown(ROOT))
    assert (ROOT/'docs/EXPERIMENT_INDEX.md').read_text(encoding='utf-8')==render(data),'Generated catalog is stale'
    print('PASS catalog:',json.dumps(counts))


if __name__=='__main__':main()

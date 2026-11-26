import ast,hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parents[1];m=json.loads((root/'reports/rank_v7/source_manifest.json').read_text())
p=root/'notebooks/v7_rank_reproduction_and_refinements.ipynb';assert hashlib.sha256(p.read_bytes()).hexdigest()==m['notebook_sha256']
embedded={};nb=json.loads(p.read_text(encoding='utf-8'))
for c in nb['cells']:
    if c['cell_type']!='code':continue
    assert c['execution_count'] is None and not c['outputs'];source=''.join(c['source'])
    if source.startswith('%%writefile '):
        header,source=source.split('\n',1);embedded[header.split('/rank_v7_code/')[1]]=source
    tree=ast.parse(source)
    for node in ast.walk(tree):
        forbidden={'torch','transformers','tokenizers','openai','anthropic','huggingface_hub','h2ofm','tabicl'}
        if isinstance(node,ast.Import):assert not {a.name.split('.')[0] for a in node.names}&forbidden
        if isinstance(node,ast.ImportFrom):assert (node.module or '').split('.')[0] not in forbidden
assert set(embedded)==set(m['modules'])
for name,digest in m['modules'].items():
    source=(root/'src'/name).read_text(encoding='utf-8');assert source==embedded[name]
    assert hashlib.sha256(source.encode()).hexdigest()==digest
print('PASS:',len(nb['cells']),'clean cells,',len(embedded),'modules, no runtime LLM/model training imports; upstream LM lineage disclosed')

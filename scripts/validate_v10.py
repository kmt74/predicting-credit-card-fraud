import ast,hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parents[1];m=json.loads((root/'reports/v10/source_manifest.json').read_text())
p=root/'notebooks/v10_fresh_train_full_ensemble_no_llm.ipynb';assert hashlib.sha256(p.read_bytes()).hexdigest()==m['notebook_sha256']
nb=json.loads(p.read_text(encoding='utf-8'));embedded={}
for cell in nb['cells']:
    if cell['cell_type']!='code':continue
    assert cell['execution_count'] is None and not cell['outputs'];source=''.join(cell['source'])
    if source.startswith('%%writefile '):
        header,source=source.split('\n',1);embedded[header.split('/v10_code/')[1]]=source
    tree=ast.parse(source)
    for n in ast.walk(tree):
        forbidden={'transformers','tokenizers','openai','anthropic','requests','httpx','urllib','huggingface_hub','h2ofm','tabicl'}
        if isinstance(n,ast.Import):assert not {a.name.split('.')[0] for a in n.names}&forbidden
        if isinstance(n,ast.ImportFrom):assert (n.module or '').split('.')[0] not in forbidden
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute):assert n.func.attr!='from_pretrained'
assert set(embedded)==set(m['modules'])
for name,digest in m['modules'].items():
    source=(root/'src'/name).read_text(encoding='utf-8');assert source==embedded[name] and hashlib.sha256(source.encode()).hexdigest()==digest
assert not any('s6e11_v4' in s or 's6e11_rank_v7.inputs' in s for s in embedded.values())
print('PASS V10:',len(nb['cells']),'clean cells,',len(embedded),'modules; no public prediction/LLM/old-anchor source')

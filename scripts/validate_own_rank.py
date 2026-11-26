import ast,hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parents[1];m=json.loads((root/'reports/own_rank/source_manifest.json').read_text())
p=root/'notebooks/v8_own_rank_fusion_logged.ipynb';assert hashlib.sha256(p.read_bytes()).hexdigest()==m['notebook_sha256']
embedded={};nb=json.loads(p.read_text(encoding='utf-8'))
for c in nb['cells']:
    if c['cell_type']!='code':continue
    assert c['execution_count'] is None and not c['outputs'];source=''.join(c['source'])
    if source.startswith('%%writefile '):
        header,source=source.split('\n',1);embedded[header.split('/own_rank_code/')[1]]=source
    tree=ast.parse(source)
    for node in ast.walk(tree):
        forbidden={'requests','urllib','httpx','torch','transformers','tokenizers','openai','anthropic','huggingface_hub','h2ofm','tabicl'}
        if isinstance(node,ast.Import):assert not {a.name.split('.')[0] for a in node.names}&forbidden
        if isinstance(node,ast.ImportFrom):
            module=node.module or '';assert module.split('.')[0] not in forbidden
            assert module not in ['s6e11_rank_v7.inputs','s6e11_rank_v7.run']
assert set(embedded)==set(m['modules'])
assert 's6e11_rank_v7/inputs.py' not in embedded
for name,digest in m['modules'].items():
    source=(root/'src'/name).read_text(encoding='utf-8');assert source==embedded[name]
    assert hashlib.sha256(source.encode()).hexdigest()==digest
print('PASS own-only:',len(nb['cells']),'clean cells,',len(embedded),'modules; no network client/public artifacts/LLM/model inference')

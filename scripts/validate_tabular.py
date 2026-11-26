import ast,hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parents[1];manifest=json.loads((root/'reports/tabular/source_manifest.json').read_text())
path=root/'notebooks/tabular_local_t4x2_no_llm.ipynb';nb=json.loads(path.read_text(encoding='utf-8'))
assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest['notebook_sha256']
embedded={}
for cell in nb['cells']:
    if cell['cell_type']!='code':continue
    assert cell['execution_count'] is None and not cell['outputs'];source=''.join(cell['source'])
    if source.startswith('%%writefile '):
        first,source=source.split('\n',1);name=first.split('/tabular_code/')[1];embedded[name]=source
    tree=ast.parse(source)
    for node in ast.walk(tree):
        forbidden={'openai','anthropic','transformers','tokenizers','sentence_transformers','requests','httpx','urllib'}
        if isinstance(node,ast.Import):assert not {a.name.split('.')[0] for a in node.names}&forbidden
        if isinstance(node,ast.ImportFrom):assert (node.module or '').split('.')[0] not in forbidden
assert set(embedded)==set(manifest['modules'])
for name,digest in manifest['modules'].items():
    source=(root/'src'/name).read_text(encoding='utf-8');assert embedded[name]==source
    assert hashlib.sha256(source.encode()).hexdigest()==digest
assert 'local_files_only=True' in embedded['s6e11_tabular/foundation.py']
assert 'allow_auto_download=False' in embedded['s6e11_tabular/foundation.py']
print(f'PASS: {len(nb["cells"])} clean cells, {len(embedded)} modules, source parity, no LLM/prediction API imports')

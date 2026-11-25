import ast,hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parents[1];manifest=json.loads((root/'reports/long/source_manifest.json').read_text())
path=root/'notebooks/v6_long_all_in_one_no_llm.ipynb';assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest['notebook_sha256']
embedded={}
for cell in json.loads(path.read_text(encoding='utf-8'))['cells']:
    if cell['cell_type']!='code':continue
    assert cell['execution_count'] is None and not cell['outputs'];source=''.join(cell['source'])
    if source.startswith('%%writefile '):
        first,source=source.split('\n',1);name=first.split('/long_code/')[1];embedded[name]=source
    tree=ast.parse(source)
    for node in ast.walk(tree):
        forbidden={'torch','transformers','tokenizers','openai','anthropic','huggingface_hub','tabpfn','requests','urllib'}
        if isinstance(node,ast.Import):assert not {v.name.split('.')[0] for v in node.names}&forbidden
        if isinstance(node,ast.ImportFrom):assert (node.module or '').split('.')[0] not in forbidden
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute):assert node.func.attr not in ['from_pretrained','load_state_dict_from_url']
assert set(embedded)==set(manifest['module_sha256'])
for name,sha in manifest['module_sha256'].items():
    source=(root/'src'/name).read_text(encoding='utf-8');assert source==embedded[name]
    assert hashlib.sha256(source.encode()).hexdigest()==sha
print(f'PASS LONG: {len(embedded)} modules, notebook syntax/source parity, no neural/LLM/network model loading imports')

"""Standard-library check for source/notebook parity and prohibited dependencies."""
import ast
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
manifest = json.loads((root/'reports/v6/source_manifest.json').read_text())
notebook_path = root/'notebooks/v6_encoded_residual_no_llm.ipynb'
assert hashlib.sha256(notebook_path.read_bytes()).hexdigest() == manifest['notebook_sha256']
nb = json.loads(notebook_path.read_text(encoding='utf-8'))
embedded = {}
for cell in nb['cells']:
    if cell['cell_type'] != 'code':
        continue
    assert cell['execution_count'] is None and not cell['outputs']
    source = ''.join(cell['source'])
    if source.startswith('%%writefile '):
        first, source = source.split('\n', 1)
        embedded[Path(first.split(' ', 1)[1]).name] = source
    ast.parse(source)
assert set(embedded) == set(manifest['module_sha256'])
for name, expected in manifest['module_sha256'].items():
    source = (root/'src/s6e11_v6'/name).read_text(encoding='utf-8')
    assert embedded[name] == source
    assert hashlib.sha256(source.encode()).hexdigest() == expected
    tree = ast.parse(source)
    forbidden = {'transformers', 'tokenizers', 'openai', 'anthropic', 'litellm', 'vllm',
                 'huggingface_hub', 'sentence_transformers', 'tabpfn', 'requests', 'urllib'}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert not {a.name.split('.')[0] for a in node.names} & forbidden
        if isinstance(node, ast.ImportFrom):
            assert (node.module or '').split('.')[0] not in forbidden
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            assert node.func.attr not in ['from_pretrained', 'load_state_dict_from_url']
print(f'PASS V6: {len(embedded)} embedded modules match source; notebook syntax; no LLM/network model-loading imports.')

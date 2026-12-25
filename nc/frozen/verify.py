from pathlib import Path
import json,hashlib,ast,gzip
import numpy as np
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(Path('reveal.json'))==Path('COMMITMENT').read_text().strip()
for p in Path('.').glob('*.py'):ast.parse(p.read_text())
for p in Path('.').glob('*.json'):json.loads(p.read_text())
files=list(Path('models').glob('*.json'))
assert len(files)==24
for p in files:
    r=json.loads(p.read_text())
    assert sha(p.with_suffix('.npz'))==r['model']
    assert r['frozen_before']==r['frozen_after']
    assert len(p.with_suffix('.jsonl').read_text().splitlines())==384
for p in Path('reads').glob('*.gz'):
    t=json.loads(gzip.decompress(p.read_bytes()))
    assert t['trace']['query_after_seal']
    np.testing.assert_array_equal(t['trace']['result']['logits'],t['ref'])
assert len(list(Path('reads').glob('*.gz')))==6
for k,n in [('confirm',75),('codec_dev',75),('stream',24),('dev',281)]:
    count=len(list(Path(k).glob('*.npz')))
    assert count==n,(k,count)
for p in Path('.').rglob('*.npz'):
    with np.load(p,allow_pickle=False) as f:
        for k in f:
            assert np.isfinite(f[k]).all(),(p,k)
print('Verified 24 models, 9216 updates, six sealed restores, seed commitment and finite arrays.')

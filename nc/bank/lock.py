from base import *
def arrayhash(p):
    with np.load(p) as f:
        return {name:{'shape':list(f[name].shape),'dtype':str(f[name].dtype),'sha256':hashlib.sha256(f[name].tobytes()).hexdigest()} for name in f}
paths=[Path(f'fit{k}.npz') for k in ('11','10','01','00')]
path=Path('FIT_LOCK.json')
if path.exists():
    ref=json.loads(path.read_text())
    for p in paths:
        assert arrayhash(p)==ref[str(p)]['tensors']
    print('fitted parameter hashes PASS')
else:
    assert sys.argv[1:]==['create']
    path.write_text(json.dumps({str(p):dict(sha256=sha(p),size=p.stat().st_size,tensors=arrayhash(p)) for p in paths},indent=2))

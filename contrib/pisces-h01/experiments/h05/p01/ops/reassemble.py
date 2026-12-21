"""Reconstruct all exact research inputs/results from private archives.
Usage: python reassemble.py /path/to/archives /path/to/output
"""
import hashlib,json,zipfile,sys,pathlib
archives=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
m=json.loads((archives/'Pisces-H05-P0.1-DELIVERY-MANIFEST.json').read_text())
def sha(b):return hashlib.sha256(b).hexdigest()
for rec in m['files']:
    p=(out/rec['path']).resolve()
    if not p.is_relative_to(out.resolve()):raise ValueError('path outside destination')
    p.parent.mkdir(parents=True,exist_ok=True);h=hashlib.sha256();at=0
    with p.open('wb') as f:
        for part in sorted(rec['parts'],key=lambda x:x['offset']):
            assert part['offset']==at
            with zipfile.ZipFile(archives/part['archive']) as z:
                b=z.read(part['entry']);assert len(b)==part['bytes'] and sha(b)==part['sha256']
                f.write(b);h.update(b);at+=len(b)
    assert at==rec['bytes'] and h.hexdigest()==rec['sha256'],rec['path']
print('Reconstructed and verified',len(m['files']),'files')

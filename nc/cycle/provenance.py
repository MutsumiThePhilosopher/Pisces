from pathlib import Path
import hashlib,json,platform,sys
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
files=['../replay/data.py','../replay/schema.py','../next/binding/model.py','../next/binding/bridge.py','../next/binding/train.py','../next/binding/common.py','../next/eval_oss.py','../next/sources.py','../next/fit.py','../next/engine.py','../ENV.lock','../UPSTREAM_LOCK.json','../next/LEDGER.json']
files+=list(Path('../next/weights').glob('*.npz'))+list(Path('../next/binding/weights').glob('*.npz'))+list(Path('../next/binding/aux').glob('*.npz'))
files+=list(Path('../../contrib/pisces-h01/experiments/h05/harness').glob('*.py'))
record=dict(branch='research/h05-nc',base='85a2b7309836e184101f3888d0c0e8f2b351175c',previous='415f8a612dae3c0d07f0c89870d80279ccbf603c',python=sys.version,platform=platform.platform(),sha256={str(p):digest(p) for p in files})
Path('BASELINE_MANIFEST.json').write_text(json.dumps(record,indent=2,sort_keys=True))

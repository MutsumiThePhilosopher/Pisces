"""Convert exact final escaped newline typo to standard JSON, retaining raw hash."""
import argparse,hashlib,json,re
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args()
out=a.run/'normalized_json';out.mkdir(exist_ok=True)
audit={}
for filename in ('manifest.json','develop.json','context_ablation.json','progress.jsonl'):
 raw=(a.run/filename).read_bytes();t=raw.decode()
 if filename.endswith('.json'):
  if t.endswith(chr(92)+'n'):t=t[:-2]
  parsed=json.loads(t);normalized=json.dumps(parsed,indent=2,allow_nan=False)+'\n'
 else:
  sep=chr(92)+'n'
  rows=[json.loads(x) for x in t.replace(sep+'{','\n{').removesuffix(sep).splitlines() if x]
  normalized=''.join(json.dumps(x,allow_nan=False)+'\n' for x in rows)
 (out/filename).write_text(normalized)
 audit[filename]={'raw_sha256':hashlib.sha256(raw).hexdigest(),'standard_sha256':hashlib.sha256(normalized.encode()).hexdigest(),'transform':'remove/split escaped trailing record separator; no numeric changes'}
(out/'normalization_audit.json').write_text(json.dumps(audit,indent=2)+'\n')

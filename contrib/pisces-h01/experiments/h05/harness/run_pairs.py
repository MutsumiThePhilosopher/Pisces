"""N02 supplemental sealed paired histories; no outcome-based case selection."""
from pathlib import Path
import sys,json,time
import numpy as np
from harness import ResearchSession,filehash
BASE=Path(__file__).resolve().parents[1]/"baselines"
sys.path.insert(0,str(BASE))
import data
import torch

def main():
    torch.set_num_threads(1)
    out=Path(__file__).with_name('pairs');out.mkdir(exist_ok=True)
    rows=[]
    for i,seed in enumerate((11,23,47)):
        model=BASE/'results'/f'gru-s{seed}.npz'
        sessions=[ResearchSession(core_path=BASE/'core.py',model_path=model,mode='N-closed',scope='synthetic_world',max_state_bytes=1024).initialize() for _ in range(2)]
        for s in sessions:s.prepare_closed(ticks=0,elapsed=0)
        t_world=time.time_ns();h,truth=data.history(953101+i*1407,'test','delay',24)
        hx=[]
        for x in h.events:
            y=x.copy()
            if y[data.OPS['set']] or y[data.OPS['correct']]:y[25:29]=np.roll(y[25:29],1)
            hx.append(y)
        with torch.no_grad():
            for s,events in zip(sessions,(h.events,hx)):
                for x in events:s.observe(x)
        # Both states are fully encoded and their hashes committed before question generation.
        hashes=[s.checkpoint()['sha256'] for s in sessions];t_states=time.time_ns(); holder={}
        def generate_query():
            case=data.score_query(h,truth,174000+i*1703);holder['q']=case.query.copy();holder['y']=int(case.expected);return case.query
        a=sessions[0].closed_readout(generate_query)
        b=sessions[1].closed_readout(lambda:holder['q'].copy())
        la=np.asarray(a['result']['logits']);lb=np.asarray(b['result']['logits']);y=holder['y'];y2=(y+1)%4
        rows.append({'seed':seed,'world_seed':953101+i*1407,'query_seed':174000+i*1703,'scope':'synthetic_world',
                     'both_sealed_before_world':all(z['sealed']['sealed_wall_ns']<=t_world for z in (a,b)),
                     'states_before_question':t_states<=a['query_started_wall_ns'],'state_hashes':hashes,
                     'state_hashes_correctly_restored':[a['sealed']['checkpoint_sha256'],b['sealed']['checkpoint_sha256']]==hashes,
                     'state_bytes':[a['sealed']['state_bytes'],b['sealed']['state_bytes']],'profile_sha256':a['profile_sha256'], 'model_sha256':a['model_sha256'],
                     'logits_a':la.tolist(),'logits_b':lb.tolist(),'logits_differ':not np.allclose(la,lb),
                     'pred_a':int(la.argmax()),'pred_b':int(lb.argmax()),'expected_a':y,'expected_b':y2,
                     'both_correct':bool(la.argmax()==y and lb.argmax()==y2),
                     'prediction_category_changes':bool(la.argmax()!=lb.argmax())})
        (out/f'raw-{seed}-A.json').write_text(json.dumps(a,indent=2));(out/f'raw-{seed}-B.json').write_text(json.dumps(b,indent=2))
    n=len(rows);scores={'pairs':rows,'n':n,'both_correct':sum(r['both_correct'] for r in rows),'changed_logits':sum(r['logits_differ'] for r in rows),'changed_class':sum(r['prediction_category_changes'] for r in rows),
                       'harness_source_hashes':{p.name:filehash(p) for p in sorted(Path(__file__).resolve().parent.glob('*.py'))},'scope':'supplemental sealed N02, exact same question both histories; tiny fixed sample, not independent generalization proof'}
    (out/'manifest.json').write_text(json.dumps(scores,indent=2));print(json.dumps(scores,indent=2))

if __name__=='__main__':main()

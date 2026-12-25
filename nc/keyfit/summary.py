from pathlib import Path
import csv,numpy as np
a=list(csv.DictReader(open('metrics.csv')))
keys='raw latest both stable obsolete known early easy near'.split()
with open('summary.csv','w') as f:
    w=csv.writer(f)
    w.writerow(['prefix','model',*keys])
    for n in ['0','1','3','8','31']:
        for model in ['orig','control','ctrl_keys','keys','values','both']:
            rows=[r for r in a if r['prefix']==n and r['model']==model and r['layout']=='all']
            assert len(rows)==3
            w.writerow([n,model,*[np.mean([float(r[k]) for r in rows]) if rows[0][k] else '' for k in keys]])

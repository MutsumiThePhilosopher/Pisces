from data import *
d=np.load('inputs.npz')
rows=json.load(open('sources.json'))['rows']
dev=[r[0] for r,v in zip(rows,d['dev']) if v]
y={g:execute(g,dev) for g in banks}
assert np.array_equal(y['equiv'],y['base'][[0,1,2,4,5]])
np.savez_compressed('truth.npz',**y)
print(time.process_time(),resource.getrusage(0).ru_maxrss)

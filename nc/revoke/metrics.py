import numpy as np,csv,sys
def save(name,rows):
    with open(name,'w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def results(data,mode,head):
    w=data['words']
    def read(k):
        z=data[f'{mode}_{k}_{head}']
        ok=z[:,:,18]>=0
        v=(z[:,:,:18]>0)@(2**np.arange(18))
        return ok,v
    def isv(k,j,value):return read(k)[0][:,j]&(read(k)[1][:,j]==value)
    def reject(k,j):return ~read(k)[0][:,j]
    side=[]
    for j in (0,1):
        b=1-j;old=w[:,2*j+1];stable=w[:,2*b+1];new=w[:,9]
        key=lambda k:k+str(j)
        r,z,n,t,c,f,g=[key(k) for k in 'rz nwcfg'.replace(' ','')]
        pre=isv('pre',j,old)
        fix=isv(r,b,stable)
        revoked=reject(r,j)
        zero=isv(z,j,0)
        local=revoked&isv(key('r')[:1]+str(b),j,old)
        hit=isv(r,j,old)
        row=dict(pre=pre,reset=revoked,stale=hit,raw_stale=read(r)[1][:,j]==old,zero=zero,joint=revoked&zero,stable=fix,stable_pre=isv('pre',b,stable),stable_zero=isv(z,b,stable),local=local,absent=reject('abs',2),abs_stable=isv('abs',j,old),easy=reject(r,3),near=reject(r,4),revision=isv(n,j,new),rewrite=isv(t,j,new),control_rewrite=isv(c,j,new),rewrite_stable=isv(t,b,stable),control_stable=isv(c,b,stable),rewrite_old=isv(t,j,old),f_reset=reject(f,j),f_other=isv(f,b,new),f_pair=reject(f,j)&isv('f'+str(b),j,new),g_reset=reject(g,j),g_other=isv(g,b,new),g_pair=reject(g,j)&isv('g'+str(b),j,new))
        side.append(row)
    return {k:np.stack([r[k] for r in side],1) for k in side[0]}
def run(prefix):
    data=dict(np.load(prefix+'.npz'))
    rows=[];raw={}
    for tag in data:
        if '_pre_' not in tag:continue
        mode,head=tag.split('_pre_')
        vals=results(data,mode,head)
        physical=np.column_stack([data['rev'],1-data['rev']])
        for role,mask in [('all',np.ones_like(physical,bool)),('first',physical==0),('second',physical==1)]:
            pre=vals['pre']&mask
            r=dict(mode=mode,head=head,role=role,n=mask.sum(),pre_correct=pre.sum(),conditional=vals['stale'][pre].mean() if pre.any() else '')
            r.update({k:v[mask].mean() for k,v in vals.items()})
            r.update(loss_pre=r['stable_pre']-r['stable'],loss_zero=r['stable_zero']-r['stable'],loss_rewrite=r['control_stable']-r['rewrite_stable'])
            rows.append(r)
        for k,v in vals.items():raw[mode+'_'+head+'_'+k]=v
    save(prefix+'.csv',rows)
    np.savez_compressed(prefix+'_decisions.npz',**raw)
if __name__=='__main__':run(sys.argv[1])

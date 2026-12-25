from probe import *
def main():
    assert sha('reveal.json')==Path('COMMITMENT').read_text().strip()
    wt,_,ft=signals(47200000,128)
    w,y,f=signals(json.loads(Path('reveal.json').read_text())['seed'],64)
    assert not set(map(tuple,w[:,:4]))&set(map(tuple,wt[:,:4]))
    raw=dict(words=w,y=y);rows=[]
    with np.load('fit.npz') as coeff:
        np.testing.assert_array_equal(wt,coeff['words'])
        for d in cuts:
            test=design(d,f)
            for k,a in design(d,ft).items():
                t=test[k]
                idx=k+str(d)
                np.testing.assert_array_equal(h(a),coeff[idx+'hash'])
                proj=center(a,a).T@coeff[idx]
                z=center(t,a)@proj
                assert np.isfinite(z).all()
                raw[idx]=z
                same=(t[::2]==t[1::2]).all(-1)
                mask=y[::2]!=y[1::2]
                for name,p in zip(['probe','rolled'],np.split(z,2,axis=1)):
                    ok=(p>0)==y
                    exact=ok.reshape(-1,2,18).all(2)
                    rows.append(dict(suffix=d,component=k,arm=name,bit=ok.mean(),exact=exact.mean(),first=exact[:,0].mean(),second=exact[:,1].mean(),both=(exact[::2]&exact[1::2]).mean(),informative=ok[mask.repeat(2,0)].mean(),paired_informative=(ok[::2]&ok[1::2])[mask].mean(),identical=same.sum()))
    save('scores.csv',rows)
    np.savez_compressed('pred.npz',**raw);meter()
if __name__=='__main__':main()

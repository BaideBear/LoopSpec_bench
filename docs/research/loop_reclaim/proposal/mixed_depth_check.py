"""CPU reference for the mixed-depth recurrence, not Huginn, FA3 or a speed test.

Runs a toy, weight-tied, causal attention block. Compares both owners' hidden
states and K/V against independent evaluations. Tests stale KV and wrong bank
negative controls. The same QKV/O matrices serve different recurrence depths.
"""
import numpy as np
D=16
def mm(x,y):
    result=np.einsum('ik,kj->ij',x,y,optimize=False)
    assert np.all(np.isfinite(result))
    return result

def test_case(seed, prior, p, b_len, target=32, shallow=8, keep=8):
    rng=np.random.default_rng(seed)
    wqkv=rng.normal(size=(D,3*D))/D**.5
    wo=rng.normal(size=(D,D))/D**.5
    wi=rng.normal(size=(D,D))/D**.5
    wc=rng.normal(size=(D,32))/D**.5
    a=rng.normal(size=(prior+16,D))
    b=rng.normal(size=(b_len,D))
    def step(items,wrong=False):
        # Input tuple contains an owner-specific KV map, BASE loop index,
        # carried state and immutable input injection including position.
        h=np.concatenate([x[2] for x in items])
        inp=np.concatenate([x[3] for x in items])
        q,k,v=np.split(mm(h,wqkv),3,axis=-1)
        outs=[];off=0;offs=[]
        for i,(cache,layer,hidden,_) in enumerate(items):
            n=len(hidden);idx=slice(off,off+n);offs.append(idx)
            prefix=cache.get(layer)
            keys,values=k[idx],v[idx]
            if prefix is not None:
                keys,values=[np.concatenate((prev,curr)) for prev,curr in zip(prefix,(keys,values))]
            cache[layer]=(keys,values)
            if wrong and i==1:
                # Cross-owner read, a negative control that must be detectable.
                xk,xv=items[0][0][items[0][1]]
                keys,values=np.vstack([xk,keys]),np.vstack([xv,values])
            scores=mm(q[idx],keys.T)/D**.5
            scores[np.triu_indices(n,1+len(keys)-n,m=len(keys))]=-np.inf
            z=np.exp(scores-scores.max(axis=1,keepdims=True))
            outs.append(mm((z/z.sum(axis=1,keepdims=True)),values))
            off+=n
        out=np.tanh(.55*h+.65*(mm(np.concatenate(outs),wo))+.5*(mm(inp,wi)))
        return [out[idx].copy() for idx in offs]
    def advance(cache,x,base,end,h=None):
        if h is None:h=x.copy()
        for r in range(base,end):
            h=step([(cache,r,h,x)])[0]
        return h
    def run(fault=''):
        ca,cb={},{}
        advance(ca,a[:prior],0,target)
        ah=advance(ca,a[prior:],0,shallow)[:keep]
        ax=a[prior:prior+keep]
        for r in range(shallow):
            ca[r]=tuple(x[:prior+keep] for x in ca[r])
        pre=target-shallow
        carried=[]
        if p:carried.append(advance(cb,b[:p],0,pre))
        bx=b[p:p+16-keep];bh=bx.copy()
        for j in range(pre):
            # The dense projections always have 16 rows. Attention is per owner.
            ah,bh=step([(ca,j+shallow,ah,ax),
                        (cb,j if fault!='wrong_depth' else j+shallow,bh,bx)],fault=='cross_owner')
        carried.append(bh)
        suffix=b[p+16-keep:]
        if len(suffix):carried.append(advance(cb,suffix,0,pre))
        bh=advance(cb,b,pre,target,np.concatenate(carried))
        return ca,cb,ah,bh
    ar,br={},{}
    # Full 16-wide verification. Causality guarantees retained rows agree.
    ah_ref=advance(ar,a,0,target)[prior:prior+keep]
    bh_ref=advance(br,b,0,target)
    ca,cb,ah,bh=run()
    def err(x,y):return float(np.max(np.abs(x-y)))
    errors=[err(ah,ah_ref),err(bh,bh_ref)]
    for l in range(target):
        for i in (0,1):
            errors.extend([err(ca[l][i],ar[l][i][:prior+keep]),err(cb[l][i],br[l][i])])
    assert max(errors)<1e-10
    assert np.array_equal((mm(ah,wc)).argmax(-1),(mm(ah_ref,wc)).argmax(-1))
    assert np.array_equal((mm(bh,wc)).argmax(-1),(mm(bh_ref,wc)).argmax(-1))
    assert err(run("cross_owner")[-1],bh_ref)>1e-7
    # Verify rollback by truncating all A banks to a shorter committed prefix,
    # appending a correction and comparing the next state with a clean replay.
    n=prior+keep//2
    for l in range(target):
        ca[l]=tuple(x[:n] for x in ca[l])
    correction=rng.normal(size=(1,D))
    nxt=advance(ca,correction,0,target)
    expected=advance({},np.concatenate((a[:n],correction)),0,target)[-1:]
    errors.append(err(nxt,expected))
    assert errors[-1] < 1e-10
    # A misdirected write skips the first bank or corrupts its contents.
    broken=run('wrong_depth')[1][0][0]
    assert broken.shape!=br[0][0].shape or err(broken,br[0][0])>1e-7
    return max(errors)

if __name__=='__main__':
    cases=[(s,3+s, 0 if s%2 else 8,24+s, t,m,k)
           for s in range(8) for t,m in [(32,8),(4,1)] for k in [4,8,12]]
    print('cases',len(cases),'max abs error',max(test_case(*c) for c in cases))

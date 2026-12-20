from evaluate_C_margins import ROOT,OUT,CONDITIONS,RepairWorker,json,np,file_sha256
from gol.core import step_batch
from concurrent.futures import ThreadPoolExecutor
import csv
dest=ROOT.parent/'dichte_C'
def controls():
    import torch
    from gol.cnn import ReverseCNN,probabilities
    torch.set_num_threads(4)
    rng=np.random.default_rng(120262)
    dest.mkdir(exist_ok=True)
    cases=json.loads((OUT/'faelle.json').read_text())
    for c,b in CONDITIONS.items():
        model=ReverseCNN(c,activation='leaky_relu')
        ck=ROOT/c/'best.pt'
        model.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True)['state_dict'])
        for d in cases:
            if d['condition']!=c:continue
            assert d['checkpoint']==file_sha256(ck)
            t=np.array(d['target'],np.uint8)
            h,w=t.shape
            assert t.sum()==40
            path=dest/f'{c}_{h}x{w}.npz'
            found={};draws=0
            while len(found)<100 and draws<500000:
                p=rng.integers(1,10,(1024,1,1))/10
                a=(rng.random((1024,h,w))<p).astype(np.uint8)
                targets=step_batch(a,b)
                draws+=len(a)
                for i in np.flatnonzero(targets.sum((1,2))==40):
                    key=targets[i].tobytes()
                    if key!=t.tobytes():found.setdefault(key,a[i].copy())
                    if len(found)==100:break
            assert len(found)==100
            source=np.stack(list(found.values()))
            x=step_batch(source,b)
            assert (x.sum((1,2))==40).all()
            pred=(probabilities(model,x)>=.5).astype(np.uint8)
            yield c,b,path,source,x,pred,draws
def run():
    workers=[RepairWorker('greedy_local') for _ in range(10)]
    try:
        with ThreadPoolExecutor(10) as pool:
            for c,b,path,source,x,pred,draws in controls():
                greedy=pred.copy();local=pred.copy()
                def repair(k):
                    for i in range(k,100,10):
                        r=workers[k].measure(x[i],pred[i],c,60)
                        assert r['status'] not in ('TIMEOUT','ERROR') and not any(a['global_scope'] for a in r['attempts'])
                        greedy[i]=r.get('pre_sat_candidate',pred[i])
                        local[i]=r['predecessor']
                list(pool.map(repair,range(10)))
                wrong=np.stack([(step_batch(z,b)!=x).sum((1,2)) for z in (pred,greedy,local)])
                assert (np.diff(wrong,axis=0)<=0).all()
                np.savez_compressed(path,source=source,X=x,cnn=pred,greedy=greedy,local=local,wrong=wrong,draws=draws)
                print(path.name,draws,(wrong==0).sum(1),flush=True)
    finally:
        for worker in workers:worker.close()
if __name__=='__main__':run()

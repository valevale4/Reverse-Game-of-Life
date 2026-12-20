"""Nested training sets for the 32,396-example single-size control."""
import numpy as np
from pathlib import Path
import json,shutil,argparse
from experiment_data import CONDITIONS,load_split,density_bins,board_id,file_sha256,save_json
from gol.core import step_batch
ROOT=Path(__file__).resolve().parent
def build(out):
    out.mkdir(exist_ok=False)
    report=dict(seed=12026,source_probabilities=[i/10 for i in range(1,10)],original=8099,total=32396,
                rule='Keep A, add unique targets from equal draws per source probability. Match 10 target-density bins, reallocate shortages to nearest available bin. Exclude held-out targets of both boundaries.',groups=[])
    for n in (5,10,15,20):
        src=ROOT/f'data_cnn_equal/N{n}'
        forbidden=set()
        for c in CONDITIONS:
            for s in ('validation','test'):
                forbidden.update(load_split(src/c/f'{s}.npz',c,n,s)['target_id'])
        for j,(c,b) in enumerate(CONDITIONS.items()):
            dest=out/f'N{n}'/c
            dest.mkdir(parents=True)
            old=load_split(src/c/'train.npz',c,n,'train')
            avoid=forbidden.union(old['target_id'])
            want=3*np.bincount(density_bins(old['X']),minlength=10)
            rng=np.random.default_rng(np.random.SeedSequence([12026,n]))
            # Each row is a new candidate, indexed by its round and probability.
            rounds=80000 if n==5 else 10000
            probs=np.tile(np.arange(1,10)/10,rounds)
            y=(rng.random((len(probs),n,n),dtype=np.float32)<probs[:,None,None]).astype(np.uint8)
            x=np.concatenate([step_batch(y[i:i+4096],b) for i in range(0,len(y),4096)])
            sample=np.random.default_rng([12026,n,j])
            perm=sample.permutation(len(x))
            _,idx=np.unique(np.packbits(x[perm].reshape(len(x),-1),axis=1),axis=0,return_index=True)
            pool=perm[idx]
            pool=np.array([i for i in pool if board_id(x[i]) not in avoid])
            bins=density_bins(x[pool])
            possible=np.bincount(bins,minlength=10)
            take=np.minimum(want,possible)
            for k,missing in enumerate(want-take):
                for z in sorted(range(10),key=lambda z:abs(k-z)):
                    add=min(missing,possible[z]-take[z])
                    take[z]+=add
                    missing-=add
                    if missing==0:break
                assert missing==0
            sel=np.concatenate([sample.choice(pool[bins==k],int(q),replace=False) for k,q in enumerate(take)])
            X=np.concatenate([old['X'],x[sel]])
            Y=np.concatenate([old['y'],y[sel]])
            assert len(X)==32396
            ids=np.array([board_id(a) for a in X])
            assert len(set(ids))==len(ids) and not set(ids)&forbidden
            np.savez_compressed(dest/'train.npz',X=X,y=Y,target_id=ids,task='reverse',boundary=b.value,n=n,split='train',
                target_density=X.mean((1,2)),target_population=X.sum((1,2)),predecessor_density=Y.mean((1,2)),
                source_probability=np.r_[old['source_probability'],probs[sel]],new_candidate_index=np.r_[np.full(8099,-1),sel],
                original_train_index=np.r_[np.arange(8099),np.full(len(sel),-1)],additional_seed=12026)
            checked=load_split(dest/'train.npz',c,n,'train')
            for split in ('validation.npz','test.npz'):
                shutil.copy2(src/c/split,dest/split)
                assert file_sha256(src/c/split)==file_sha256(dest/split)
            entry=dict(n=n,condition=c,draws_per_probability=rounds,available_new=possible.tolist(),desired=(4*want//3).tolist(),
                       actual=np.bincount(density_bins(X),minlength=10).tolist(),shifted=int(abs(take-want).sum()//2),
                       mean_density_before=float(old['X'].mean()),mean_density_after=float(X.mean()),
                       original_sha256=file_sha256(src/c/'train.npz'),hashes={s:file_sha256(dest/f'{s}.npz') for s in ('train','validation','test')})
            print(n,c,entry['shifted'],entry['desired'],entry['actual'],flush=True)
            report['groups'].append(entry)
            save_json(out/'manifest.json',report)
            del x,y
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=ROOT/'data_cnn_C_32396')
    build(p.parse_args().output)

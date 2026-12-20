"""Evaluate the frozen mixed-size models and compare paired predictions."""
from pathlib import Path
import json,sys,time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from experiment_data import CONDITIONS, save_json, file_sha256
from gol.core import step_batch
from local_repair_worker import RepairWorker
from run_hslu_cases import target_board, scalar_forward

ROOT=Path(__file__).resolve().parent
BASE=ROOT/'auswertungen/cnn'
OUT=BASE/'mixed_leaky_seed42'
SIZES=(5,10,15,20)

def hslu(c,folder):
    import torch
    from gol.cnn import ReverseCNN, probabilities
    torch.set_num_threads(4)
    checkpoint=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
    model=ReverseCNN(c,activation='leaky_relu')
    model.load_state_dict(checkpoint['state_dict'])
    result=[]
    worker=RepairWorker('greedy_local')
    try:
        for gap in (2,1):
            target=target_board(gap)
            pred=(probabilities(model,target[None])[0]>=.5).astype(np.uint8)
            r=worker.measure(target,pred,c,60)
            assert r['status'] not in ('TIMEOUT','ERROR')
            boards=[pred,np.asarray(r.get('pre_sat_candidate',pred),np.uint8),np.asarray(r['predecessor'],np.uint8)]
            forwards=[scalar_forward(x,CONDITIONS[c]) for x in boards]
            wrong=[int((x!=target).sum()) for x in forwards]
            assert wrong[-1]==r['wrong_after'] and not any(a['global_scope'] for a in r['attempts'])
            result.append(dict(condition=c,gap=gap,wrong=wrong,target=target.tolist(),cnn=pred.tolist(),
                               forward=[x.tolist() for x in forwards],repair=r,checkpoint=file_sha256(folder/'best.pt')))
            print('HSLU',c,gap,wrong,flush=True)
    finally:worker.close()
    save_json(folder/'hslu.json',result)

def group(c,n,folder):
    path=folder/f'N{n}_repairs.npz'
    if path.exists():return
    with np.load(folder/f'N{n}.npz') as z:
        targets,cnn,ids=z['X'],z['predecessor'],z['target_id']
    with np.load(BASE/f'testvergleich_leaky_seed42/life_12_leaky/N{n}/{c}/test_predictions.npz') as z:
        np.testing.assert_array_equal(z['X'],targets)
        np.testing.assert_array_equal(z['target_id'],ids)
    greedy=cnn.copy()
    local=cnn.copy()
    statuses=['']*len(ids)
    def process(indices):
        worker=RepairWorker('greedy_local')
        try:
            for i in indices:
                r=worker.measure(targets[i],cnn[i],c,60)
                if r['status'] in ('TIMEOUT','ERROR'):raise RuntimeError(r['status'])
                assert not any(a['global_scope'] for a in r['attempts'])
                statuses[i]=r['status']
                greedy[i]=r.get('pre_sat_candidate',cnn[i])
                local[i]=r['predecessor']
        finally:worker.close()
    with ThreadPoolExecutor(10) as pool:
        list(pool.map(process,[range(k,len(ids),10) for k in range(10)]))
    wrong=np.stack([(step_batch(x,CONDITIONS[c])!=targets).sum((1,2)) for x in [cnn,greedy,local]])
    assert (np.diff(wrong,axis=0)<=0).all()
    np.savez_compressed(path,target_id=ids,greedy=greedy,local=local,wrong=wrong,status=statuses)
    print(c,n,len(ids),(wrong==0).sum(1),flush=True)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=OUT)
    parser.add_argument('conditions',nargs='*')
    args=parser.parse_args()
    OUT=args.output
    for c in args.conditions or CONDITIONS:
        folder=OUT/c
        while not (folder/'test.json').exists():time.sleep(5)
        if not (folder/'hslu.json').exists():hslu(c,folder)
        for n in SIZES:group(c,n,folder)

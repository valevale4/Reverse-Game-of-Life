"""Paired HSLU margin sweep using the two frozen N20 C checkpoints."""
import csv,json
import numpy as np
from evaluate_mixed import BASE, CONDITIONS, file_sha256, save_json, RepairWorker, target_board, scalar_forward
from gol.core import step

ROOT=BASE/'single_C_32396_seed42'/'N20'
OUT=ROOT.parent/'hslu_randabstand'
def run():
    import torch
    from gol.cnn import ReverseCNN, probabilities
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    results=[]
    for c,boundary in CONDITIONS.items():
        folder=ROOT/c
        ck=folder/'best.pt'
        digest=file_sha256(ck)
        controls={d['gap']:d for d in json.loads((folder/'hslu.json').read_text())}
        model=ReverseCNN(c,activation='leaky_relu')
        model.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True)['state_dict'])
        model.eval()
        worker=RepairWorker('greedy_local')
        try:
            for gap in (2,1):
                for margin in range(1,5):
                    target=target_board(gap,margin)
                    pred=(probabilities(model,target[None])[0]>=.5).astype(np.uint8)
                    r=worker.measure(target,pred,c,60)
                    assert r['status'] not in ('TIMEOUT','ERROR')
                    boards=[pred,np.asarray(r.get('pre_sat_candidate',pred),np.uint8),np.asarray(r['predecessor'],np.uint8)]
                    forwards=[scalar_forward(x,boundary) for x in boards]
                    assert all(np.array_equal(step(x,boundary),y) for x,y in zip(boards,forwards))
                    wrong=[int((x!=target).sum()) for x in forwards]
                    assert wrong[-1]==r['wrong_after'] and not any(a['global_scope'] for a in r['attempts'])
                    if margin==1:
                        old=controls[gap]
                        assert old['checkpoint']==digest and old['cnn']==pred.tolist() and old['wrong']==wrong and old['forward']==[x.tolist() for x in forwards]
                    print(c,gap,margin,target.shape,wrong,r['status'],flush=True)
                    results.append(dict(condition=c,gap=gap,margin=margin,wrong=wrong,target=target.tolist(),cnn=pred.tolist(),
                                        forward=[x.tolist() for x in forwards],repair=r,checkpoint=digest))
        finally:worker.close()
    assert len(results)==16
    save_json(OUT/'faelle.json',results)
    with (OUT/'vergleich.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f,delimiter=';')
        w.writerow(['Rand','Buchstabenabstand','Randabstand','Brett','Zellen','Fehler CNN','Fehler Zellkorrektur','Fehler lokal','Status','SAT-Versuche'])
        for d in results:
            h,l=np.shape(d['target'])
            w.writerow([d['condition'],d['gap'],d['margin'],f'{h}x{l}',h*l,*d['wrong'],d['repair']['status'],len(d['repair']['attempts'])])
if __name__=='__main__':run()

"""Train C, a separate 32,396-example Leaky ReLU network per size and boundary."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
from pathlib import Path
import json,time
import torch
import numpy as np
from run_cnn import checked_splits,score
from experiment_data import file_sha256,save_json,CONDITIONS
from gol.cnn import ReverseCNN,probabilities
from gol.differentiable_life import rule_loss
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data_cnn_C_32396'
BASE=ROOT/'auswertungen/cnn'
OUT=BASE/'single_C_32396_seed42'
def verify(n,c):
    src=DATA/f'N{n}'/c
    entry=next(r for r in json.loads((DATA/'manifest.json').read_text())['groups'] if (r['n'],r['condition'])==(n,c))
    ref=json.loads((BASE/f'results_cnn_leaky_seed42/N{n}/{c}/config.json').read_text())
    for s,digest in entry['hashes'].items():
        assert file_sha256(src/(s+'.npz'))==digest
        if s!='train':assert digest==ref['sources'][s]
    assert entry['original_sha256']==ref['sources']['train']
    data=checked_splits(src,c,n)
    assert len(data['train']['X'])==32396
    with np.load(ROOT/f'data_cnn_equal/N{n}/{c}/train.npz') as a:
        for key in ('X','y'):np.testing.assert_array_equal(a[key],data['train'][key][:8099])
    return data,entry

def train(n,c,data,entry,out):
    out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(42)
    rng=np.random.default_rng(42)
    model=ReverseCNN(c,activation='leaky_relu').cuda()
    opt=torch.optim.Adam(model.parameters(),lr=.001,fused=True)
    cfg=dict(n=n,condition=c,variant='C',seed=42,depth=12,width=32,activation='leaky_relu',negative_slope=.01,
             use_mask=True,batch_size=128,lr=.001,objective='rule',binary_weight=.01,epochs=100,patience=15,
             sources=entry['hashes'],torch=str(torch.__version__),device=torch.cuda.get_device_name(),examples=32396,
             updates_per_epoch=254,code_sha256=file_sha256(Path(__file__)),shifted=entry['shifted'])
    save_json(out/'config.json',cfg)
    trainx,val=[torch.tensor(data[s]['X'][:,None],device='cuda',dtype=torch.float32) for s in ('train','validation')]
    best=None
    history=[]
    start=time.perf_counter()
    graph=None
    static=torch.empty_like(trainx[:128])
    def backward(x):
        opt.zero_grad(set_to_none=False)
        loss=rule_loss(model(x).sigmoid(),x,c)[0]
        loss.backward()
        return loss
    for epoch in range(1,101):
        model.train()
        batches=list(torch.randperm(len(trainx),device='cuda').split(128))
        rng.shuffle(batches)
        total=torch.zeros((),device='cuda')
        for j,idx in enumerate(batches):
            x=trainx.index_select(0,idx)
            if len(idx)==128 and (epoch>1 or j>=4):
                static.copy_(x)
                if graph is None:
                    graph=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        graph_loss=backward(static)
                graph.replay()
                loss=graph_loss
            else:
                loss=backward(x)
            opt.step()
            total+=loss.detach()*len(idx)
        model.eval()
        preds=[]
        vl=torch.zeros((),device='cuda')
        with torch.no_grad():
            for x in val.split(256):
                p=model(x).sigmoid()
                preds.append(p[:,0]>=.5)
                vl+=rule_loss(p,x,c)[0]*len(x)
        metrics=score(torch.cat(preds).cpu().numpy().astype(np.uint8),data['validation'],c)
        key=(metrics['valid_boards'],-metrics['mean_wrong_target_cells'],-vl.item()/len(val))
        if best is None or key>best:
            chosen=epoch
            best=key
            torch.save(dict(state_dict=model.state_dict(),config=cfg,epoch=epoch),out/'best.tmp')
            (out/'best.tmp').replace(out/'best.pt')
        history.append(dict(epoch=epoch,train_loss=total.item()/32396,validation_loss=-key[2],best_epoch=chosen,**metrics))
        save_json(out/'history.json',history)
        if epoch%10==0 or epoch==1:print(n,c,epoch,chosen,round(metrics['validity'],4),round(time.perf_counter()-start,1),flush=True)
        if epoch-chosen>=15:break
    save_json(out/'training_summary.json',dict(epochs=epoch,best_epoch=chosen,seconds=time.perf_counter()-start))
    del graph
    model.load_state_dict(torch.load(out/'best.pt',map_location='cpu',weights_only=True)['state_dict'])
    model.cpu()
    test=data['test']
    pred=(probabilities(model,test['X'])>=.5).astype(np.uint8)
    np.savez_compressed(out/f'N{n}.npz',target_id=test['target_id'],X=test['X'],predecessor=pred)
    save_json(out/'test.json',score(pred,test,c))
if __name__=='__main__':
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    for n in (5,10,15,20):
        for c in CONDITIONS:
            out=OUT/f'N{n}'/c
            if (out/'test.json').exists():continue
            data,entry=verify(n,c)
            with torch.cuda.stream(torch.cuda.Stream()):
                train(n,c,data,entry,out)
            torch.cuda.synchronize()

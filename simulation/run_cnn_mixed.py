"""One shared fully convolutional network per boundary, four sizes."""
from pathlib import Path
import argparse, time, json, os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from run_cnn import checked_splits, score
from experiment_data import file_sha256, save_json
from gol.cnn import ReverseCNN, probabilities
from gol.differentiable_life import rule_loss

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'auswertungen/cnn/mixed_leaky_seed42'
SIZES=(5,10,15,20)

def train(c, out, device, small=False):
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    rng=np.random.default_rng(42)
    data={}
    hashes={}
    for n in SIZES:
        folder=ROOT/f'data_cnn_equal/N{n}/{c}'
        data[n]=checked_splits(folder,c,n)
        hashes[n]={s:file_sha256(folder/f'{s}.npz') for s in data[n]}
        old=json.loads((ROOT/f'auswertungen/cnn/results_cnn_leaky_seed42/N{n}/{c}/config.json').read_text())
        assert hashes[n]==old['sources'] and len(data[n]['train']['X'])==8099
    out.mkdir(parents=True,exist_ok=False)
    if small:
        from experiment_data import stratified_indices
        from run_cnn import subset_payload
        for n in SIZES:
            full=data[n]['train']
            ids=stratified_indices(full['X'],2024 if n==20 else 2025,np.random.SeedSequence([42,n,int(c=='fixed_live')]))
            assert len(np.unique(ids))==len(ids)
            np.save(out/f'N{n}_train_indices.npy',ids)
            data[n]['train']=subset_payload(full,ids)
    examples=sum(len(d['train']['X']) for d in data.values())
    updates=sum((len(d['train']['X'])+127)//128 for d in data.values())
    assert (examples,updates)==((8099,64) if small else (32396,256))
    model=ReverseCNN(c,activation='leaky_relu').to(device)
    opt=torch.optim.Adam(model.parameters(),lr=.001, fused=device=='cuda')
    cfg=dict(examples=examples,updates_per_epoch=updates,variant="B" if small else "D",condition=c,sizes=SIZES,seed=42,depth=12,width=32,activation='leaky_relu',negative_slope=.01,use_mask=True,
             batch_size=128,lr=.001,objective='rule',binary_weight=.01,epochs=100,patience=15,sources=hashes,
             torch=str(torch.__version__),device=device,parameters=sum(p.numel() for p in model.parameters()),
             code_sha256=file_sha256(Path(__file__)),selection='pooled validity, fewer wrong cells, lower mean validation loss',
             counts={n:{s:len(d['X']) for s,d in v.items()} for n,v in data.items()})
    save_json(out/'config.json',cfg)
    X={s:{n:torch.tensor(data[n][s]['X'][:,None],dtype=torch.float32,device=device) for n in SIZES} for s in ('train','validation')}
    best=None
    history=[]
    start=time.perf_counter()
    for epoch in range(1,101):
        model.train()
        batches=[(n,idx) for n in SIZES for idx in torch.randperm(len(X['train'][n]),device=device).split(128)]
        rng.shuffle(batches)
        total=torch.zeros((),device=device)
        for n,idx in batches:
            x=X['train'][n].index_select(0,idx)
            opt.zero_grad(set_to_none=True)
            loss=rule_loss(model(x).sigmoid(),x,c)[0]
            loss.backward()
            opt.step()
            total+=loss.detach()*len(idx)
        model.eval()
        val_loss=valid=wrong=count=0
        groups={}
        with torch.no_grad():
            for n,x in X['validation'].items():
                pred=[]
                for batch in x.split(256):
                    p=model(batch).sigmoid()
                    pred.append(p[:,0]>=.5)
                    val_loss+=rule_loss(p,batch,c)[0].item()*len(batch)
                stats=score(torch.cat(pred).cpu().numpy().astype(np.uint8),data[n]['validation'],c)
                groups[n]=stats
                valid+=stats['valid_boards']
                wrong+=round(stats['mean_wrong_target_cells']*len(x))
                count+=len(x)
        key=(valid,-wrong,-val_loss)
        if best is None or key>best:
            best=key
            chosen=epoch
            torch.save(dict(config=cfg,state_dict=model.state_dict(),epoch=epoch),out/'best.tmp')
            (out/'best.tmp').replace(out/'best.pt')
        history.append(dict(epoch=epoch,train_loss=total.item()/examples,validation_loss=val_loss/count,
                            valid=valid,count=count,groups=groups,best_epoch=chosen,seconds=time.perf_counter()-start))
        save_json(out/'history.json',history)
        print(c,epoch,valid,count,chosen,round(history[-1]['seconds'],2),flush=True)
        if epoch-chosen>=15:break
    save_json(out/'training_summary.json',dict(epochs=epoch,best_epoch=chosen,seconds=history[-1]['seconds']))
    model.load_state_dict(torch.load(out/'best.pt',map_location='cpu',weights_only=True)['state_dict'])
    model.cpu()
    metrics={}
    for n in SIZES:
        test=data[n]['test']
        pred=(probabilities(model,test['X'])>=.5).astype(np.uint8)
        metrics[n]=score(pred,test,c)
        np.savez_compressed(out/f'N{n}.npz',target_id=test['target_id'],X=test['X'],predecessor=pred)
    save_json(out/'test.json',metrics)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',default='cuda',choices=['cpu','cuda'])
    parser.add_argument('--output',type=Path)
    parser.add_argument('--variant-b',action='store_true')
    parser.add_argument('--conditions',nargs='+',default=['torus','fixed_live'])
    args=parser.parse_args()
    output=args.output or (OUT.with_name('mixed_B_8099_seed42') if args.variant_b else OUT)
    for c in args.conditions:train(c,output/c,args.device,args.variant_b)

"""Resume original intersection AL/SSL on the unchanged split and label cap."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from scipy.io import loadmat
from main import build_parser,fit,infer,committee_infer,metrics
from models.resnet import ResNet18
from models.lossnet import LossNet
p=argparse.ArgumentParser()
p.add_argument('--source',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
for k,d,t in [('patch-size',25,int),('epochs',60,int),('lr',.003,float),('batch',32,int),('cycles',3,int),('subset',2000,int),('addendum',1000,int),('pseudo',300,int),('confidence',.99,float),('label-budget',814,int),('seed',20261010,int)]:
    p.add_argument('--'+k,type=t,default=d)
r=p.parse_args()
assert r.patch_size%2==1 and r.label_budget<=814
s=torch.load(r.source,map_location='cpu')
split=np.load(r.source.parent/'split.npz')
gt=loadmat(Path(s['config']['data_dir'])/'label.mat')['label'].ravel().astype('int64')
labeled=np.asarray(s['labeled'],dtype='int64')
pseudo={int(k):int(v) for k,v in s['pseudo_labels'].items()}
assert len(labeled)<=r.label_budget
pool=split['pool'];val=split['validation'];test=split['test']
assert not np.intersect1d(pool,np.union1d(val,test)).size
assert np.isin(labeled,pool).all() and np.isin(list(pseudo),pool).all()
a=build_parser().parse_args([])
for k in ['data_dir','momentum','weight_decay','loss_weight','grad_clip']:
    setattr(a,k,s['config'][k])
a.lr=r.lr;a.epochs=r.epochs;a.batch=r.batch;a.augment=True
a.milestones=[int(r.epochs*.7)];a.epoch_loss=0
torch.set_num_threads(4);torch.manual_seed(r.seed);rng=np.random.default_rng(r.seed)
device='cuda';committee=[]
for w in s['committee']:
    n,m=ResNet18(3).to(device),LossNet().to(device)
    n.load_state_dict(w['backbone']);m.load_state_dict(w['module'])
    committee.append((n,m))
image=loadmat(Path(a.data_dir)/'ALLData.mat')['ALLData'].reshape(512,512,9,order='F').astype('float32')
pad=r.patch_size//2;image=np.pad(image,((pad,pad),(pad,pad),(0,0)),mode='symmetric')
r.output.mkdir(parents=True,exist_ok=True)
np.savez(r.output/'split.npz',**{k:split[k] for k in split.files})
cfg=dict(s['config']);cfg.update({k:str(v) if isinstance(v,Path) else v for k,v in vars(r).items()})
cfg.update(augment=True,validation_only=True,epoch_loss=0,milestones=a.milestones,tuning_stage='Continued original intersection AL/SSL; unchanged validation/test split')
(r.output/'config.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf8')
history=[];best=-1;start=time.time()
for cycle in range(r.cycles):
    unlabeled=np.setdiff1d(pool,np.union1d(labeled,list(pseudo)))
    subset=rng.permutation(unlabeled)[:r.subset]
    uncertainty=[];certain=[];predictions=[]
    for n,m in committee:
        pred,conf,unc=infer(n,m,image,subset,r.batch,device)
        predictions.append(pred)
        uncertainty.append(set(np.argsort(unc)[-r.addendum:]))
        good=np.argsort(conf)[::-1][:r.pseudo]
        certain.append(set(good[conf[good]>=r.confidence]))
    selected=np.array(sorted(set.intersection(*uncertainty)),dtype='int64')
    new=subset[selected][:max(0,r.label_budget-len(labeled))]
    labeled=np.union1d(labeled,new)
    for i in new:pseudo.pop(int(i),None)
    for k in set.intersection(*certain):
        if predictions[0][k]==predictions[1][k]==predictions[2][k] and subset[k] not in labeled:
            pseudo[int(subset[k])]=int(predictions[0][k])
    np.savez(r.output/f'selection_cycle_{cycle+1}.npz',candidates=subset,newly_labeled=new,pseudo_indices=np.array(sorted(pseudo)),pseudo_targets=np.array([pseudo[i] for i in sorted(pseudo)]))
    ids=np.array(sorted(set(labeled)|set(pseudo)),dtype='int64');manual=set(labeled)
    assert len(labeled)<=814 and np.isin(ids,pool).all()
    targets=np.array([gt[i]-1 if i in manual else pseudo[i] for i in ids])
    print(f'Cycle {cycle+1}: labeled={len(labeled)}, queried={len(new)}, pseudo={len(pseudo)}',flush=True)
    for j,(n,m) in enumerate(committee):
        print(f'Branch {j+1}',flush=True);fit(n,m,image,ids,targets,a,device)
    result=metrics(gt[val]-1,committee_infer(committee,image,val,r.batch,device))
    result.update(evaluation_role='validation',cycle=cycle+1,labeled=len(labeled),queried=len(new),pseudo=len(pseudo))
    history.append(result)
    ck={'committee':[{'backbone':n.state_dict(),'module':m.state_dict()} for n,m in committee],'labeled':labeled,'pseudo_labels':pseudo,'config':cfg,'cycle':cycle+1,'final_update':True}
    torch.save(ck,r.output/'final.pt')
    if result['oa']>best:
        best=result['oa'];torch.save(ck,r.output/'best.pt')
        (r.output/'best_validation.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    (r.output/'metrics.json').write_text(json.dumps(history,indent=2),encoding='utf8')
    print(f"VALIDATION OA={result['oa']:.4%} Kappa={result['kappa']:.6f}",flush=True)
print(f'DONE best={best:.4%}, seconds={time.time()-start:.1f}',flush=True)


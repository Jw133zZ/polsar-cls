"""Controlled CNN, pseudo-label SS-CNN, and LP-based AL experiments.
All splits and label budgets come from existing SSAL runs. Test is read only
after validation selects a checkpoint. Three equal backbones for every method.
"""
import argparse,json,sys,time,random,hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy.io import loadmat
ROOT=Path(__file__).resolve().parent.parent
SOURCES={
'flevoland':ROOT/'flevoland_training/runs/precision_patch15_aug/best.pt',
'xian':ROOT/'xian_training/runs/xian_tuning_20261010/active25/best.pt',
'san_francisco':ROOT/'san_francisco_training/runs/san_francisco_mssal/refine_patch15_aug/best.pt'}
p=argparse.ArgumentParser()
p.add_argument('--dataset',choices=list(SOURCES),required=True)
p.add_argument('--method',choices=['CNN','SS-CNN','AL'],required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--cycles',type=int,default=9)
p.add_argument('--epochs',type=int,default=40)
p.add_argument('--initial-epochs',type=int,default=80)
p.add_argument('--lr',type=float,default=.03)
p.add_argument('--batch',type=int,default=32)
p.add_argument('--seed',type=int,default=0)
p.add_argument('--bootstrap-supervised',type=Path,default=None)
r=p.parse_args()
scene_dir=ROOT/(r.dataset+'_training')
sys.path.insert(0,str(scene_dir))
from main import Scene,loader,ranking_loss
from models.resnet import ResNet18
from models.lossnet import LossNet
torch.set_num_threads(4)
torch.manual_seed(r.seed);np.random.seed(r.seed);random.seed(r.seed)
device='cuda'
source=SOURCES[r.dataset];ssal=torch.load(source,map_location='cpu')
split=np.load(source.parent/'split.npz')
original_cfg=ssal['config'];budget=len(ssal['labeled']);classes=15 if r.dataset=='flevoland' else 3 if r.dataset=='xian' else 5
gt2=loadmat(Path(original_cfg['data_dir'])/'label.mat')['label'].astype('int64')
height,width=gt2.shape;gt=gt2.ravel()
raw=loadmat(Path(original_cfg['data_dir'])/'ALLData.mat')['ALLData']
image=raw.reshape(height,width,-1,order='F').astype('float32')
patch=int(original_cfg['patch_size']);pad=patch//2
image=np.pad(image,((pad,pad),(pad,pad),(0,0)),mode='symmetric')
pool=split['pool'];val=split['validation'];test=split['test'];initial=split['initial']
assert np.isin(initial,pool).all() and not np.intersect1d(pool,np.union1d(val,test)).size
rng=np.random.default_rng(r.seed+1701)
# Equal random manual samples for CNN and SS-CNN, never SSAL-selected labels.
random_manual=np.union1d(initial,rng.choice(np.setdiff1d(pool,initial),budget-len(initial),replace=False))
labeled=initial.copy() if r.method=='AL' else random_manual
pseudo={};committee=[(ResNet18(classes).to(device),LossNet().to(device)) for _ in range(3)]
optimizers=[torch.optim.SGD(list(n.parameters())+(list(m.parameters()) if r.method=='AL' else []),
 lr=r.lr,momentum=.9,weight_decay=5e-4) for n,m in committee]
r.output.mkdir(parents=True,exist_ok=True)
np.savez(r.output/'split.npz',**{k:split[k] for k in split.files},random_manual=random_manual)
cfg={'dataset':r.dataset,'method':r.method,'ssal_reference':str(source),'data_dir':original_cfg['data_dir'],
 'patch_size':patch,'manual_budget':budget,'initial_manual':len(initial),'backbone':'Existing ResNet18',
 'independent_backbones':3,'fusion':'Mean softmax probabilities for all four methods',
 'batch':r.batch,'initial_lr':r.lr,'momentum':.9,'weight_decay':5e-4,'augment':'D4 rotations/flips',
 'bootstrap_supervised':str(r.bootstrap_supervised) if r.bootstrap_supervised else None,'cycles':r.cycles,'initial_epochs':r.initial_epochs,'epochs_per_cycle':r.epochs,'seed':r.seed,
 'candidate_subset':int(original_cfg['subset']),'pseudo_top_k':int(original_cfg['pseudo']),
 'pseudo_confidence':float(original_cfg['confidence']),
 'al_ranking':'Mean LP predicted loss; highest values queried, no pseudo-labels',
 'lp_formula':'Same literal Eq.5 implemented by existing SSAL code',
 'selection':'Best held-out validation OA; no test-driven selection',
 'protocol':original_cfg['protocol'],'split_file_sha256':hashlib.sha256((source.parent/'split.npz').read_bytes()).hexdigest()}
(r.output/'config.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf8')
def metric(y,pred):
 cm=np.bincount(y*classes+pred,minlength=classes*classes).reshape(classes,classes)
 total=int(cm.sum());oa=float(np.trace(cm)/total);support=cm.sum(1)
 recalls=np.divide(cm.diagonal(),support,out=np.zeros(classes),where=support>0)
 pe=float((cm.sum(0).astype('float64')*support).sum()/total**2)
 return {'oa':oa,'kappa':(oa-pe)/(1-pe),'samples':total,'class_accuracy':recalls.tolist(),'confusion_matrix':cm.tolist()}
@torch.no_grad()
def infer(ids,need_lp=False):
 probs=[];unc=[]
 for n,m in committee:n.eval();m.eval()
 for batch_number,(x,_) in enumerate(loader(image,ids,batch=256)):
  x=x.to(device);pv=[];uv=[]
  for n,m in committee:
   scores,_,feat=n(x);pv.append(scores.softmax(1))
   if need_lp:uv.append(m(feat).flatten())
  probs.append(torch.stack(pv).mean(0).cpu().numpy())
  if len(ids)>50000 and (batch_number+1)%500==0:print(f'Test prediction progress: {min((batch_number+1)*256,len(ids))}/{len(ids)}',flush=True)
  if need_lp:unc.append(torch.stack(uv).mean(0).cpu().numpy())
 return np.concatenate(probs),np.concatenate(unc) if need_lp else None
history=[];best=-1.;global_epoch=0;start=time.time();start_cycle=0
resume=r.output/'resume.pt'
if resume.exists():
 state=torch.load(resume,map_location='cpu')
 assert state['config']==cfg
 for (n,m),w,o,os in zip(committee,state['committee'],optimizers,state['optimizers']):
  n.load_state_dict(w['backbone']);m.load_state_dict(w['module']);o.load_state_dict(os)
 labeled=state['labeled'];pseudo=state['pseudo_labels'];history=state['history'];best=state['best']
 global_epoch=state['global_epoch'];start_cycle=state['next_cycle']
 rng.bit_generator.state=state['np_rng'];torch.set_rng_state(state['torch_rng'])
 torch.cuda.set_rng_state_all(state['cuda_rng'])
 print('RESUMED',start_cycle,flush=True)
elif r.bootstrap_supervised is not None:
 assert r.method=='SS-CNN'
 warm=torch.load(r.bootstrap_supervised,map_location='cpu')
 assert not warm['pseudo_labels'] and np.array_equal(warm['labeled'],labeled) and warm['cycle']==1
 for (n,m),w in zip(committee,warm['committee']):
  n.load_state_dict(w['backbone']);m.load_state_dict(w['module'])
 global_epoch=r.initial_epochs;start_cycle=1
 remaining=np.setdiff1d(pool,labeled);candidate=rng.permutation(remaining)[:cfg['candidate_subset']]
 cp,_=infer(candidate);conf=cp.max(1);pred=cp.argmax(1)
 selected=np.argsort(conf)[::-1][:cfg['pseudo_top_k']];selected=selected[conf[selected]>=cfg['pseudo_confidence']]
 for k in selected:pseudo[int(candidate[k])]=int(pred[k])
 np.savez(r.output/'pseudo_bootstrap.npz',candidates=candidate,confidence=conf,selected=candidate[selected],targets=pred[selected])
 print(f'BOOTSTRAP own supervised warm-up {r.initial_epochs} epochs; continuing with {len(pseudo)} pseudo labels',flush=True)
for cycle in range(start_cycle,r.cycles):
 ids=np.array(sorted(set(labeled)|set(pseudo)),dtype='int64');manual=set(labeled)
 targets=np.array([gt[i]-1 if i in manual else pseudo[i] for i in ids],dtype='int64')
 assert np.isin(ids,pool).all() and not np.intersect1d(ids,np.union1d(val,test)).size
 ds=Scene(image,ids,targets)
 tx=torch.stack([ds[i][0] for i in range(len(ds))]).to(device);ty=torch.from_numpy(targets).to(device)
 epochs=r.initial_epochs if cycle==0 else r.epochs
 lr=r.lr if cycle<2 else r.lr*.3 if cycle<4 else r.lr*.1 if cycle<6 else r.lr*.03
 print(f'{r.dataset} {r.method} cycle={cycle+1}/{r.cycles} manual={len(labeled)} pseudo={len(pseudo)} lr={lr}',flush=True)
 for j,((net,module),opt) in enumerate(zip(committee,optimizers)):
  for g in opt.param_groups:g['lr']=lr
  for epoch in range(epochs):
   net.train();module.train();order=torch.randperm(len(ids),device=device);total=0
   for positions in order.split(r.batch):
    # Avoid BN's unsupported one-item final batch for tiny spatial blocks.
    if len(positions)==1:positions=torch.cat([positions,order[:1]])
    x=tx[positions].clone();y=ty[positions]
    rotations=torch.randint(0,4,(len(x),),device=device)
    for k in [1,2,3]:
     mask=rotations==k;x[mask]=torch.rot90(x[mask],k,(-2,-1))
    mask=torch.rand(len(x),device=device)<.5;x[mask]=x[mask].flip(-1)
    opt.zero_grad(set_to_none=True);scores,_,features=net(x)
    ce=F.cross_entropy(scores,y,reduction='none');loss=ce.mean()
    if r.method=='AL':
     if global_epoch+epoch>120:features=[f.detach() for f in features]
     loss=loss+ranking_loss(module(features).flatten(),ce)
    if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
    loss.backward();torch.nn.utils.clip_grad_norm_(list(net.parameters())+(list(module.parameters()) if r.method=='AL' else []),5,error_if_nonfinite=True)
    opt.step();total+=loss.item()*len(positions)
   if epoch==0 or (epoch+1)%20==0 or epoch+1==epochs:
    print(f' branch={j+1} epoch={epoch+1}/{epochs} loss={total/len(ids):.5f}',flush=True)
 global_epoch+=epochs
 del tx,ty
 vp,_=infer(val);result=metric(gt[val]-1,vp.argmax(1))
 result.update(evaluation_role='validation',cycle=cycle+1,manual_labels=len(labeled),pseudo_labels=len(pseudo),epochs=global_epoch)
 history.append(result)
 checkpoint={'committee':[{'backbone':n.state_dict(),'module':m.state_dict()} for n,m in committee],
  'labeled':labeled.copy(),'pseudo_labels':dict(pseudo),'config':cfg,'cycle':cycle+1}
 if result['oa']>best and (r.method!='AL' or len(labeled)==budget) and (r.method!='SS-CNN' or len(pseudo)>0):
  best=result['oa'];torch.save(checkpoint,r.output/'best.pt')
  (r.output/'best_validation.json').write_text(json.dumps(result,indent=2),encoding='utf8')
 (r.output/'validation_history.json').write_text(json.dumps(history,indent=2),encoding='utf8')
 print(f"VALIDATION OA={result['oa']:.4%} Kappa={result['kappa']:.6f}",flush=True)
 if cycle+1<r.cycles and r.method!='CNN':
  remaining=np.setdiff1d(pool,np.union1d(labeled,list(pseudo)))
  candidate=rng.permutation(remaining)[:cfg['candidate_subset']]
  cp,unc=infer(candidate,r.method=='AL')
  if r.method=='AL':
   rounds_left=max(1,r.cycles-3-cycle);query=min(int(np.ceil((budget-len(labeled))/rounds_left)),len(candidate))
   new=candidate[np.argsort(unc,kind='stable')[::-1][:query]]
   labeled=np.union1d(labeled,new)
   np.savez(r.output/f'query_{cycle+1}.npz',candidates=candidate,lp_scores=unc,queried=new)
  else:
   conf=cp.max(1);pred=cp.argmax(1);selected=np.argsort(conf)[::-1][:cfg['pseudo_top_k']]
   selected=selected[conf[selected]>=cfg['pseudo_confidence']]
   for k in selected:pseudo[int(candidate[k])]=int(pred[k])
   np.savez(r.output/f'pseudo_{cycle+1}.npz',candidates=candidate,confidence=conf,selected=candidate[selected],targets=pred[selected])
 assert len(labeled)<=budget
 resume_state=dict(checkpoint,labeled=labeled,pseudo_labels=pseudo,optimizers=[o.state_dict() for o in optimizers],
  history=history,best=best,global_epoch=global_epoch,next_cycle=cycle+1,np_rng=rng.bit_generator.state,
  torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all())
 torch.save(resume_state,r.output/'resume.tmp.pt');(r.output/'resume.tmp.pt').replace(resume)
# Select solely by validation, then run full original test.
state=torch.load(r.output/'best.pt',map_location='cpu')
for (n,m),w in zip(committee,state['committee']):
 n.load_state_dict(w['backbone']);m.load_state_dict(w['module'])
assert not np.intersect1d(np.union1d(state['labeled'],list(state['pseudo_labels'])),np.union1d(val,test)).size
tp,_=infer(test);prediction=tp.argmax(1);result=metric(gt[test]-1,prediction)
result.update(evaluation_role='test',dataset=r.dataset,method=r.method,checkpoint=str((r.output/'best.pt').resolve()),
 manual_labels=len(state['labeled']),manual_budget=budget,pseudo_labels=len(state['pseudo_labels']),validation_selected_cycle=state['cycle'],
 patch_size=patch,validation_oa=best,tta=1,elapsed_seconds=time.time()-start)
np.save(r.output/'test_predictions.npy',prediction+1)
(r.output/'test_metrics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
print(f"DONE TEST OA={result['oa']:.4%}, Kappa={result['kappa']:.6f}, seconds={time.time()-start:.1f}",flush=True)


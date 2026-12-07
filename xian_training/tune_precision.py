"""Fixed-split, fixed-manual-budget validation-only fine tuning."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from scipy.io import loadmat
from main import build_parser,fit,committee_infer,metrics
from models.resnet import ResNet18
from models.lossnet import LossNet
from input_transform import prepare_image

p=argparse.ArgumentParser()
p.add_argument('--source',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--lr',type=float,default=.01)
p.add_argument('--batch',type=int,default=64)
p.add_argument('--epochs',type=int,default=100)
p.add_argument('--patch-size',type=int,default=13)
p.add_argument('--rounds',type=int,default=3)
p.add_argument('--drop-pseudo',action='store_true')
p.add_argument('--augment',action='store_true')
p.add_argument('--seed',type=int,default=0)
p.add_argument('--weight-decay',type=float,default=None)
p.add_argument('--speckle-window',type=int,default=None)
run=p.parse_args()
state=torch.load(run.source,map_location='cpu')
split=np.load(run.source.parent/'split.npz')
gt=loadmat(Path(state['config']['data_dir'])/'label.mat')['label'].ravel().astype('int64')
labeled=np.asarray(state['labeled'],dtype='int64')
assert len(labeled)<=814
assert np.isin(labeled,split['pool']).all()
validation=split['validation'];test=split['test']
assert len(validation) and not np.intersect1d(labeled,np.union1d(validation,test)).size
pseudo={} if run.drop_pseudo else state['pseudo_labels']
ids=np.array(sorted(set(labeled)|set(pseudo)),dtype='int64')
assert np.isin(ids,split['pool']).all()
manual=set(labeled)
targets=np.array([gt[i]-1 if i in manual else pseudo[i] for i in ids],dtype='int64')
args=build_parser().parse_args([])
for key in ['momentum','weight_decay','loss_weight','grad_clip','data_dir']:
    setattr(args,key,state['config'][key])
args.epochs=run.epochs;args.lr=run.lr;args.batch=run.batch
args.augment=run.augment
if run.weight_decay is not None: args.weight_decay=run.weight_decay
args.milestones=[max(1,int(run.epochs*.7))];args.epoch_loss=0
torch.set_num_threads(4);torch.manual_seed(run.seed)
device='cuda' if torch.cuda.is_available() else 'cpu'
committee=[]
for weights in state['committee']:
    net,module=ResNet18(3).to(device),LossNet().to(device)
    net.load_state_dict(weights['backbone']);module.load_state_dict(weights['module'])
    committee.append((net,module))
raw=loadmat(Path(args.data_dir)/'ALLData.mat')['ALLData']
image_cfg=dict(image_cfg);image_cfg['patch_size']=run.patch_size
if run.speckle_window is not None: image_cfg['speckle_window']=run.speckle_window
assert int(image_cfg.get('speckle_window',1))%2==1
image=prepare_image(raw,image_cfg)
run.output.mkdir(parents=True,exist_ok=True)
np.savez(run.output/'split.npz',**{key:split[key] for key in split.files})
cfg=dict(image_cfg)
cfg.update(source=str(run.source),lr=run.lr,batch=run.batch,epochs=run.epochs,
           patch_size=run.patch_size,subset_ratio=1.,drop_pseudo=run.drop_pseudo,
           epoch_loss=0,milestones=args.milestones,validation_only=True,
           augment=run.augment,weight_decay=args.weight_decay,
           tuning_stage='Fixed accepted samples; no further oracle queries or pseudo-label additions')
(run.output/'config.json').write_text(json.dumps(cfg,indent=2,ensure_ascii=False),encoding='utf-8')
best=-1.;history=[];start=time.time()
for round_index in range(run.rounds):
    print(f'Tuning round {round_index+1}/{run.rounds}; manual={len(labeled)}, pseudo={len(pseudo)}',flush=True)
    for branch,(net,module) in enumerate(committee):
        print(f'Branch {branch+1}',flush=True)
        fit(net,module,image,ids,targets,args,device)
    prediction=committee_infer(committee,image,validation,run.batch,device)
    result=metrics(gt[validation]-1,prediction)
    result.update(evaluation_role='validation',round=round_index+1)
    history.append(result)
    checkpoint={'committee':[{'backbone':n.state_dict(),'module':m.state_dict()} for n,m in committee],
                'labeled':labeled,'pseudo_labels':pseudo,'config':cfg,'cycle':round_index+1,'final_update':True}
    torch.save(checkpoint,run.output/'final.pt')
    if result['oa']>best:
        best=result['oa'];torch.save(checkpoint,run.output/'best.pt')
        (run.output/'best_validation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    (run.output/'metrics.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
    (run.output/'final_metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(f"VALIDATION OA={result['oa']:.4%}, AA={result['aa']:.4%}",flush=True)
    if best>.98:
        break
print(f'DONE validation best={best:.4%}, elapsed={time.time()-start:.1f}s',flush=True)

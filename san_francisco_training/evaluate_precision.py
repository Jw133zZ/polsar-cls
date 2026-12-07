"""Validation-only inference comparisons; optional final test/export after selection."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from scipy.io import loadmat,savemat
from main import loader,metrics
from models.resnet import ResNet18

p=argparse.ArgumentParser()
p.add_argument('--checkpoint',type=Path,required=True)
p.add_argument('--tta',type=int,choices=[1,8],default=1)
p.add_argument('--test',action='store_true')
p.add_argument('--export',action='store_true')
args=p.parse_args()
state=torch.load(args.checkpoint,map_location='cpu')
assert len(state['labeled'])<=814
cfg=state['config'];folder=args.checkpoint.parent
split=np.load(folder/'split.npz')
excluded=np.union1d(split['test'],split['validation'])
assert not np.intersect1d(state['labeled'],excluded).size
raw=loadmat(Path(cfg['data_dir'])/'ALLData.mat')['ALLData']
image=raw.reshape(1800,1380,9,order='F').astype('float32')
pad=cfg['patch_size']//2;image=np.pad(image,((pad,pad),(pad,pad),(0,0)),mode='symmetric')
gt=loadmat(Path(cfg['data_dir'])/'label.mat')['label'].ravel().astype('int64')
device='cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(4)
nets=[]
for weights in state['committee']:
    net=ResNet18(5).to(device)
    net.load_state_dict(weights['backbone']);net.eval();nets.append(net)
@torch.no_grad()
def predict(ids):
    predictions=[]
    for x,_ in loader(image,ids,batch=128):
        x=x.to(device);probability=None
        views=[x] if args.tta==1 else [torch.rot90(x,k,(-2,-1)).flip(-1) if flip else torch.rot90(x,k,(-2,-1)) for flip in [False,True] for k in range(4)]
        for view in views:
            for net in nets:
                prob=net(view)[0].softmax(1)
                probability=prob if probability is None else probability+prob
        predictions.append(probability.argmax(1).cpu().numpy())
    return np.concatenate(predictions)
role='test' if args.test else 'validation'
ids=split[role]
prediction=predict(ids)
result=metrics(gt[ids]-1,prediction)
result.update(evaluation_role=role,tta=args.tta,checkpoint=str(args.checkpoint),manual_labels=len(state['labeled']))
(folder/f'{role}_tta{args.tta}.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(f"{role.upper()} TTA={args.tta} OA={result['oa']:.4%}, AA={result['aa']:.4%}, Kappa={result['kappa']:.6f}",flush=True)
if args.test:
    np.save(folder/'test_predictions.npy',prediction+1)
if args.export:
    full=predict(np.arange(len(gt)))+1
    np.testing.assert_array_equal(full[ids],prediction+1)
    full=full.reshape(1800,1380)
    np.save(folder/'prediction_map.npy',full)
    savemat(folder/'prediction_map.mat',{'prediction':full,'ground_truth':gt.reshape(1800,1380)})
    print('DONE: full map and evaluation predictions agree',flush=True)

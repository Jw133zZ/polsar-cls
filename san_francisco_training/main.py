"""Runnable adaptation of the supplied PolSAR LLAL code; MATLAB data -> patches -> GPU."""
import argparse
import csv
import json
import random
import time
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat, savemat
from torch import nn
from torch.utils.data import DataLoader, Dataset
from models.resnet import ResNet18
from models.lossnet import LossNet


class Scene(Dataset):
    def __init__(self, image, indices, labels=None):
        self.image = image
        self.patch_size = image.shape[0] - 1800 + 1
        self.indices = np.asarray(indices, dtype=np.int64)
        self.labels = labels

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, k):
        i = int(self.indices[k])
        r, c = divmod(i, 1380)
        # MATLAB flattens each patch column first. Match the supplied NPY exactly.
        size = self.patch_size
        x = np.ascontiguousarray(self.image[r:r+size, c:c+size].transpose(2, 1, 0))
        y = int(self.labels[k]) if self.labels is not None else -1
        return torch.from_numpy(x), y


def loader(image, indices, labels=None, batch=128, shuffle=False):
    return DataLoader(Scene(image, indices, labels), batch_size=batch,
                      shuffle=shuffle, num_workers=0, pin_memory=torch.cuda.is_available())


def ranking_loss(pred, target):
    n = pred.numel() // 2 * 2
    if n < 2:
        return pred.sum() * 0
    pred, target = pred[:n], target[:n].detach()
    diff = (pred - pred.flip(0))[:n//2]
    # Literal printed Eq. (5), without the source implementation's margin=1.
    target_diff = (target-target.flip(0))[:n//2]
    phi = 2 * target_diff.clamp_min(0) - 1
    return (-phi*diff).clamp_min(0).mean()


def fit(net, module, image, ids, labels, args, device):
    dl = loader(image, ids, labels, args.batch, True)
    opt = torch.optim.SGD(list(net.parameters())+list(module.parameters()),
                          lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(opt, args.milestones, gamma=0.1)
    for epoch in range(args.epochs):
        net.train(); module.train()
        total = count = 0
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            if getattr(args,'augment',False):
                x=x.clone()
                rotations=torch.randint(0,4,(len(x),),device=device)
                for k in range(1,6):
                    mask=rotations==k
                    x[mask]=torch.rot90(x[mask],k,(-2,-1))
                mask=torch.rand(len(x),device=device)<.5
                x[mask]=x[mask].flip(-1)
            opt.zero_grad(set_to_none=True)
            scores, _, features = net(x)
            if epoch > args.epoch_loss:
                features = [f.detach() for f in features]
            target = nn.functional.cross_entropy(scores, y, reduction='none')
            classification_loss = target.mean()
            prediction_loss = ranking_loss(module(features).flatten(), target)
            loss = classification_loss+args.loss_weight*prediction_loss
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training loss')
            loss.backward()
            # Joint ranking/classification updates at LR=.1 can explode on tiny
            # labeled subsets. Bound the update before momentum amplifies it.
            grad_norm = nn.utils.clip_grad_norm_(
                list(net.parameters())+list(module.parameters()),
                max_norm=args.grad_clip, error_if_nonfinite=True)
            opt.step()
            total += loss.item()*len(y); count += len(y)
        scheduler.step()
        if epoch == 0 or (epoch+1) % 10 == 0 or epoch == args.epochs-1:
            print(f'  epoch {epoch+1}/{args.epochs}, samples={count}, loss={total/count:.5f}, '
                  f'ce={classification_loss.item():.5f}, rank={prediction_loss.item():.5f}, '
                  f'grad_norm={float(grad_norm):.3f}', flush=True)
    return total/count


@torch.no_grad()
def infer(net, module, image, ids, batch, device):
    net.eval(); module.eval()
    pred, confidence, uncertainty = [], [], []
    for x, _ in loader(image, ids, batch=batch):
        scores, _, features = net(x.to(device))
        conf, cls = scores.softmax(1).max(1)
        pred.append(cls.cpu().numpy()); confidence.append(conf.cpu().numpy())
        uncertainty.append(module(features).flatten().cpu().numpy())
    return tuple(np.concatenate(a) for a in (pred, confidence, uncertainty))


def metrics(y, pred):
    cm = np.bincount(y*5+pred, minlength=25).reshape(5,5)
    n = cm.sum(); oa = np.trace(cm)/n
    support = cm.sum(1)
    recalls = np.divide(cm.diagonal(), support, out=np.zeros(5), where=support>0)
    pe = (cm.sum(0)*support).sum()/n**2
    return {'oa':float(oa), 'aa':float(recalls[support>0].mean()),
            'kappa':float((oa-pe)/(1-pe)), 'samples':int(n),
            'class_accuracy':recalls.tolist(), 'confusion_matrix':cm.tolist()}


@torch.no_grad()
def committee_infer(committee, image, ids, batch, device):
    """Average class probabilities; paper does not specify final fusion rule."""
    for net, module in committee:
        net.eval(); module.eval()
    predictions=[]
    for x, _ in loader(image, ids, batch=batch):
        x=x.to(device)
        probabilities=torch.stack([net(x)[0].softmax(1) for net,_ in committee]).mean(0)
        predictions.append(probabilities.argmax(1).cpu().numpy())
    return np.concatenate(predictions)


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', type=Path, default=Path(__file__).parent/'data')
    p.add_argument('--output', type=Path, default=Path(__file__).parent/'runs'/'san_francisco_mssal')
    # Paper: 10 cycles, 13x13 patches, 4 initial samples per class, 80% subsets.
    # Source config.py: 200 epochs, batch 128, LR .1, milestone 160, EPOCHL 120.
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--cycles', type=int, default=10)
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--lr', type=float, default=0.1)
    p.add_argument('--patch-size', type=int, default=13)
    p.add_argument('--initial-per-class', type=int, default=4)
    p.add_argument('--initial-total', type=int, default=50, help='Random initial labels; 0 uses initial-per-class')
    p.add_argument('--subset-ratio', type=float, default=.8)
    p.add_argument('--momentum', type=float, default=.9)
    p.add_argument('--weight-decay', type=float, default=5e-4)
    p.add_argument('--milestones', type=int, nargs='+', default=[160])
    p.add_argument('--epoch-loss', type=int, default=120)
    p.add_argument('--loss-weight', type=float, default=1.)
    p.add_argument('--grad-clip', type=float, default=5., help='Maximum joint gradient norm for numerical stability')
    p.add_argument('--subset', type=int, default=400)
    p.add_argument('--addendum', type=int, default=200)
    p.add_argument('--pseudo', type=int, default=100)
    p.add_argument('--confidence', type=float, default=.9, help='Minimum confidence for pseudo-labels')
    p.add_argument('--pool-fraction', type=float, default=.10)
    p.add_argument('--initial-balanced', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--validation-fraction', type=float, default=.1, help='Fraction of original candidate pool reserved for validation')
    p.add_argument('--validation-only', action='store_true', help='Tune without evaluating test labels')
    p.add_argument('--label-budget', type=int, default=814, help='Maximum total manual labels; 0 is unlimited')
    p.add_argument('--augment', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--precision-refine', action=argparse.BooleanOptionalAction, default=True,
                   help='After MSSAL training, run validation-selected low-LR and augmented refinement stages')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--predict-all', action=argparse.BooleanOptionalAction, default=True)
    return p


def main():
    p = build_parser()
    args = p.parse_args()
    if args.epochs<1 or args.cycles<1 or not 0<args.pool_fraction<1:
        p.error('epochs/cycles must be positive; pool-fraction must be between 0 and 1')
    if args.patch_size < 3 or args.patch_size % 2 != 1:
        p.error('patch-size must be an odd integer >= 3')
    if args.initial_per_class < 1 or not 0 < args.subset_ratio <= 1:
        p.error('initial-per-class must be positive; subset-ratio must be in (0,1]')
    if args.grad_clip <= 0 or not np.isfinite(args.grad_clip):
        p.error('grad-clip must be finite and positive')
    if args.initial_total < 0:
        p.error('initial-total must be nonnegative')
    if not 0<=args.validation_fraction<.5 or (args.validation_only and not args.validation_fraction):
        p.error('validation-only requires validation-fraction in (0,.5)')
    args.output.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rng = np.random.default_rng(args.seed)
    raw = loadmat(args.data_dir/'ALLData.mat')['ALLData']
    gt = loadmat(args.data_dir/'label.mat')['label'].astype(np.int64)
    if raw.shape != (1800*1380,9) or gt.shape != (1800,1380):
        raise ValueError('Unexpected MATLAB image/label dimensions')
    image = raw.reshape(1800,1380,9,order='F').astype(np.float32)
    if not np.isfinite(image).all():
        raise ValueError('Non-finite image')
    padding = args.patch_size // 2
    image = np.pad(image, ((padding,padding),(padding,padding),(0,0)), mode='symmetric')
    gt = gt.ravel()
    labeled=[]; pool=[]
    for cls in range(1,6):
        candidates = rng.permutation(np.flatnonzero(gt==cls))
        count=int(len(candidates)*args.pool_fraction)
        if not args.initial_total:
            if len(candidates)<args.initial_per_class:
                raise ValueError(f'Class {cls} has too few initial samples')
            count=max(count,args.initial_per_class)
            labeled.extend(candidates[:args.initial_per_class])
        pool.extend(candidates[:count])
    pool = np.array(sorted(set(pool)),dtype=np.int64)
    test = np.setdiff1d(np.flatnonzero(gt>0),pool)
    validation=[]
    if args.validation_fraction:
        split_rng=np.random.default_rng(args.seed+2026)
        for cls in range(1,6):
            candidates=np.setdiff1d(pool[gt[pool]==cls],labeled)
            count=max(1,int(len(candidates)*args.validation_fraction))
            validation.extend(split_rng.choice(candidates,count,replace=False))
        validation=np.array(sorted(validation),dtype=np.int64)
        pool=np.setdiff1d(pool,validation)
    else:
        validation=np.array([],dtype=np.int64)
    if args.initial_total:
        if args.initial_total>len(pool):
            raise ValueError('initial-total exceeds training pool')
        if args.initial_balanced:
            if args.initial_total<5:
                raise ValueError('Balanced initialization needs at least 5 samples')
            labeled=[]
            quotas=np.full(5,args.initial_total//5)
            quotas[rng.permutation(5)[:args.initial_total%5]]+=1
            for cls,count in enumerate(quotas,1):
                labeled.extend(rng.choice(pool[gt[pool]==cls],count,replace=False))
        else:
            labeled=rng.choice(pool,args.initial_total,replace=False)
    labeled = np.array(sorted(labeled),dtype=np.int64)
    evaluation=validation if len(validation) else test
    evaluation_role='validation' if len(validation) else 'test'
    unlabeled = np.setdiff1d(pool,labeled)
    pseudo_labels = {}
    np.savez(args.output/'split.npz',pool=pool,test=test,validation=validation,initial=labeled)
    config = {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    config.update(device=str(device),torch_version=torch.__version__,
                  initial_samples=len(labeled),pool_samples=len(pool),test_samples=len(test),
                  validation_samples=len(validation),evaluation_role=evaluation_role,
                  protocol='Stratified random pixel split, overlapping patches possible; not spatial holdout',
                  algorithm='Three independent ResNet18+LossNet models, intersection AL/SSL selection',
                  ranking_formula='Literal printed Eq.5: max(0,-(2*max(0,li-lj)-1)*(pred_i-pred_j))',
                  final_fusion='Mean class probabilities; implementation choice, unspecified in paper')
    (args.output/'config.json').write_text(json.dumps(config,indent=2,ensure_ascii=False),encoding='utf-8')
    print(f'Device={device}, initial={len(labeled)}, pool={len(pool)}, test={len(test)}',flush=True)
    print(f'Patch={args.patch_size}x{args.patch_size}, epochs={args.epochs}, cycles={args.cycles}, '
          f'batch={args.batch}, lr={args.lr}, output={args.output}',flush=True)
    committee = [(ResNet18(5).to(device), LossNet().to(device)) for _ in range(3)]
    history=[]; start=time.time(); best_oa=-1
    for cycle in range(args.cycles):
        print(f'Cycle {cycle+1}/{args.cycles}',flush=True)
        available = np.array(sorted(set(labeled)|set(pseudo_labels)),dtype=np.int64)
        manual=set(labeled)
        targets = np.array([gt[i]-1 if i in manual else pseudo_labels[i] for i in available])
        subset = rng.permutation(unlabeled)[:args.subset]
        certain_votes=[]; uncertain_votes=[]; predictions=[]
        losses=[]; branch_indices=[]
        for channel in range(3):
            print(f' Branch {channel+1}',flush=True)
            net,module=committee[channel]
            selection_size = max(2,int(len(available)*args.subset_ratio))
            selection_size -= selection_size % 2
            selection=rng.permutation(len(available))[:selection_size]
            branch_indices.append(available[selection])
            losses.append(fit(net,module,image,available[selection],targets[selection],args,device))
            if len(subset):
                pred, conf, unc = infer(net,module,image,subset,args.batch,device)
                predictions.append(pred)
                good=np.argsort(conf)[::-1][:args.pseudo]
                certain_votes.append(set(good[conf[good]>=args.confidence]))
                uncertain_votes.append(set(np.argsort(unc)[-args.addendum:]))
        selected=np.array(sorted(set.intersection(*uncertain_votes)),dtype=np.int64) if uncertain_votes else np.array([],dtype=np.int64)
        # Ground truth is accessed only for the active-learning annotation oracle.
        newly_labeled=subset[selected]
        if args.label_budget:
            newly_labeled=newly_labeled[:max(0,args.label_budget-len(labeled))]
        labeled=np.union1d(labeled,newly_labeled)
        for i in newly_labeled:
            pseudo_labels.pop(int(i),None)
        confident=set.intersection(*certain_votes) if certain_votes else set()
        for k in confident:
            if predictions[0][k]==predictions[1][k]==predictions[2][k] and subset[k] not in labeled:
                pseudo_labels[int(subset[k])]=int(predictions[2][k])
        # Algorithm 1: remove both human-labeled and pseudo-labeled samples.
        accepted=np.array(sorted(set(labeled)|set(pseudo_labels)),dtype=np.int64)
        unlabeled=np.setdiff1d(pool,accepted)
        assert not np.intersect1d(unlabeled,accepted).size
        np.savez(args.output/f'selection_cycle_{cycle+1}.npz',
                 candidates=subset,newly_labeled=newly_labeled,
                 pseudo_indices=np.array(sorted(pseudo_labels),dtype=np.int64),
                 pseudo_targets=np.array([pseudo_labels[i] for i in sorted(pseudo_labels)]),
                 unlabeled=unlabeled,branch_1=branch_indices[0],
                 branch_2=branch_indices[1],branch_3=branch_indices[2])
        # The updated sample set trains each independent branch next iteration.
        loss=float(np.mean(losses))
        print(f' Evaluating {evaluation_role} set ({len(evaluation)} pixels)',flush=True)
        pred=committee_infer(committee,image,evaluation,args.batch,device)
        result=metrics(gt[evaluation]-1,pred)
        result['evaluation_role']=evaluation_role
        result.update(cycle=cycle+1,labeled=len(labeled),pseudo=len(pseudo_labels),
                      queried=len(newly_labeled),train_loss=loss,elapsed_seconds=time.time()-start)
        history.append(result)
        print(f" OA={result['oa']:.4%}, AA={result['aa']:.4%}, labeled={len(labeled)}, pseudo={len(pseudo_labels)}",flush=True)
        (args.output/'metrics.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
        checkpoint={'committee':[{'backbone':net.state_dict(),'module':module.state_dict()}
                                 for net,module in committee],
                    'labeled':labeled,'pseudo_labels':pseudo_labels,'config':config,
                    'cycle':cycle+1}
        torch.save(checkpoint,args.output/'last.pt')
        if result['oa']>best_oa:
            best_oa=result['oa']
            torch.save(checkpoint,args.output/'best.pt')
        np.save(args.output/f'{evaluation_role}_predictions.npy',pred+1)
    with (args.output/'history.csv').open('w',newline='',encoding='utf-8') as f:
        keys=['cycle','oa','aa','kappa','labeled','pseudo','queried','train_loss','elapsed_seconds']
        writer=csv.DictWriter(f,keys,extrasaction='ignore');writer.writeheader();writer.writerows(history)
    # Final model update is required even when full-image export is disabled.
    accepted=np.array(sorted(set(labeled)|set(pseudo_labels)),dtype=np.int64)
    manual=set(labeled)
    targets=np.array([gt[i]-1 if i in manual else pseudo_labels[i] for i in accepted])
    for channel,(net,module) in enumerate(committee):
        size=max(2,int(len(accepted)*args.subset_ratio));size-=size%2
        selection=rng.permutation(len(accepted))[:size]
        print(f'Final update branch {channel+1}',flush=True)
        fit(net,module,image,accepted[selection],targets[selection],args,device)
    final_test=committee_infer(committee,image,evaluation,args.batch,device)
    final_metrics=metrics(gt[evaluation]-1,final_test)
    final_metrics['evaluation_role']=evaluation_role
    (args.output/'final_metrics.json').write_text(json.dumps(final_metrics,indent=2),encoding='utf-8')
    np.save(args.output/f'{evaluation_role}_predictions.npy',final_test+1)
    torch.save({'committee':[{'backbone':net.state_dict(),'module':module.state_dict()}
                            for net,module in committee], 'labeled':labeled,
                'pseudo_labels':pseudo_labels,'config':config,'cycle':args.cycles,
                'final_update':True},args.output/'final.pt')
    print(f"Final {evaluation_role} OA={final_metrics['oa']:.4%}, AA={final_metrics['aa']:.4%}",flush=True)
    refine=args.precision_refine and not args.validation_only
    if refine and not len(validation):
        raise ValueError('precision-refine requires a held-out validation set')
    if len(validation) and not args.validation_only and not refine:
        test_pred=committee_infer(committee,image,test,args.batch,device)
        test_result=metrics(gt[test]-1,test_pred)
        test_result['evaluation_role']='test'
        (args.output/'test_metrics.json').write_text(json.dumps(test_result,indent=2),encoding='utf-8')
        np.save(args.output/'test_predictions.npy',test_pred+1)
        print(f"TEST OA={test_result['oa']:.4%}, AA={test_result['aa']:.4%}",flush=True)
    if args.predict_all and not args.validation_only and not refine:
        print('Predicting all 2484000 pixels',flush=True)
        pred=committee_infer(committee,image,np.arange(len(gt)),args.batch,device)
        pred=(pred+1).reshape(1800,1380)
        np.save(args.output/'prediction_map.npy',pred)
        savemat(args.output/'prediction_map.mat',{'prediction':pred,'ground_truth':gt.reshape(1800,1380)})
    if refine:
        root=Path(__file__).parent
        low=args.output/'refine_lr001'
        augmented=args.output/'refine_patch15_aug'
        subprocess.run([sys.executable,'-X','utf8','-B',str(root/'tune_precision.py'),
                        '--source',str(args.output/'best.pt'),'--output',str(low),
                        '--lr','.01','--batch','64','--epochs','100','--rounds','3',
                        '--patch-size',str(args.patch_size),'--drop-pseudo'],check=True)
        low_metrics=json.loads((low/'best_validation.json').read_text(encoding='utf-8'))
        selected=low
        if low_metrics['oa']<=.98:
            subprocess.run([sys.executable,'-X','utf8','-B',str(root/'tune_precision.py'),
                            '--source',str(low/'best.pt'),'--output',str(augmented),
                            '--lr','.005','--batch','32','--epochs','100','--rounds','3',
                            '--patch-size','15','--drop-pseudo','--augment'],check=True)
            aug_metrics=json.loads((augmented/'best_validation.json').read_text(encoding='utf-8'))
            if aug_metrics['oa']>low_metrics['oa']:
                selected=augmented
        refined_metrics=json.loads((selected/'best_validation.json').read_text(encoding='utf-8'))
        # Refinement may worsen validation accuracy; preserve the stronger base model.
        if best_oa >= refined_metrics['oa']:
            selected=args.output
        command=[sys.executable,'-X','utf8','-B',str(root/'evaluate_precision.py'),
                 '--checkpoint',str(selected/'best.pt'),'--test']
        if args.predict_all: command.append('--export')
        subprocess.run(command,check=True)
        (args.output/'selected_model.json').write_text(json.dumps(
            {'checkpoint':str(selected/'best.pt'),'selection':'Validation OA only',
             'test_metrics':str(selected/'test_tta1.json')},indent=2),encoding='utf-8')
        print(f'Selected refined model: {selected}',flush=True)
    print(f'DONE: {args.output}, elapsed={time.time()-start:.1f}s',flush=True)


if __name__=='__main__':
    main()

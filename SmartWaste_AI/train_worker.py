"""Train one architecture in an isolated process and export its checkpoint/history."""
import argparse, json, time, random
from pathlib import Path
import pandas as pd
import torch
from torch import nn
from core import CLASSES, build_model, freeze_backbone
from data_utils import WasteDataset
from train import seed_all, metrics, plot_history


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--arch',required=True,choices=['custom_cnn','mobilenet_v2'])
    p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--split-csv',type=Path,required=True)
    p.add_argument('--model-dir',type=Path,required=True)
    p.add_argument('--results-dir',type=Path,required=True)
    p.add_argument('--image-size',type=int,default=96)
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--epochs',type=int,default=6)
    p.add_argument('--workers',type=int,default=0)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--pretrained',action='store_true')
    a=p.parse_args()
    seed_all(a.seed); torch.set_num_threads(min(4,torch.get_num_threads()))
    device='cuda' if torch.cuda.is_available() else 'cpu'
    rows=pd.read_csv(a.split_csv)
    train_rows=rows[rows.split=='train']
    # Decode and normalize the modest TrashNet training split once. Keeping tensors
    # in memory avoids repeated image I/O and DataLoader instability in this CPU runtime.
    ds=WasteDataset(a.data_root,train_rows,False,a.image_size)
    xs=[]; ys=[]
    for i in range(len(ds)):
        x,y=ds[i]; xs.append(x); ys.append(y)
    images=torch.stack(xs); labels=torch.tensor(ys,dtype=torch.long)
    print(f'Loaded {len(labels)} training images into memory at {a.image_size}x{a.image_size}.',flush=True)
    counts=train_rows.label.value_counts().reindex(range(len(CLASSES))).values
    weights=torch.tensor(len(train_rows)/(len(CLASSES)*counts),dtype=torch.float32,device=device)
    lossfn=nn.CrossEntropyLoss(weight=weights)
    model=build_model(a.arch,pretrained=(a.arch=='mobilenet_v2' and a.pretrained)).to(device)
    frozen=a.arch=='mobilenet_v2' and a.pretrained
    if frozen: freeze_backbone(model,a.arch)
    optimizer=torch.optim.AdamW(filter(lambda q:q.requires_grad,model.parameters()),lr=.001,weight_decay=.0001)
    history=[]; start=time.perf_counter()
    for ep in range(1,a.epochs+1):
        model.train(True)
        if frozen: model.features.eval()
        order=torch.randperm(len(labels))
        total=0.0; denominator=0.0; y_true=[]; y_pred=[]
        for ids in order.split(a.batch_size):
            xb=images[ids].to(device).clone(); yb=labels[ids].to(device)
            # Train-only random horizontal flip augmentation.
            if torch.rand(()) < 0.5: xb=torch.flip(xb,dims=[3])
            optimizer.zero_grad(set_to_none=True)
            scores=model(xb); loss=lossfn(scores,yb); loss.backward(); optimizer.step()
            mass=float(weights[yb].sum().item()); total+=float(loss.item())*mass; denominator+=mass
            y_true.extend(yb.detach().cpu().tolist()); y_pred.extend(scores.argmax(1).detach().cpu().tolist())
        tl=total/max(denominator,1e-12); tm=metrics(y_true,y_pred)
        history.append({'epoch':ep,'train_loss':tl,**{'train_'+k:v for k,v in tm.items()}})
        print(f'{a.arch} epoch {ep}/{a.epochs}: train accuracy={tm["accuracy"]:.4f}, macro-F1={tm["f1_macro"]:.4f}, loss={tl:.4f}',flush=True)
    a.model_dir.mkdir(parents=True,exist_ok=True); a.results_dir.mkdir(parents=True,exist_ok=True)
    model_path=a.model_dir/f'{a.arch}.pt'
    torch.save({'architecture':a.arch,'classes':CLASSES,'image_size':a.image_size,
                'state_dict':{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                'best_epoch':a.epochs,'pretrained':bool(frozen)},model_path)
    hist_path=a.results_dir/f'{a.arch}_history.csv'
    pd.DataFrame(history).to_csv(hist_path,index=False)
    plot_history(history,a.results_dir/f'{a.arch}_learning_curves.png',a.arch.replace('_',' ').title())
    result={'architecture':a.arch,'epochs_run':len(history),'seconds':round(time.perf_counter()-start,2),
            'parameters':sum(q.numel() for q in model.parameters()),'pretrained':bool(frozen),
            'device':device,'image_size':a.image_size,'batch_size':a.batch_size}
    (a.results_dir/f'{a.arch}_training.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__': main()

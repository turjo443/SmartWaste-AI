"""Evaluate one saved model on validation and held-out test data in a clean process."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from core import CLASSES, load_checkpoint
from data_utils import WasteDataset


def metrics(y, p):
    y=np.asarray(y,dtype=np.int64); p=np.asarray(p,dtype=np.int64)
    cm=np.zeros((len(CLASSES),len(CLASSES)),dtype=np.int64)
    np.add.at(cm,(y,p),1)
    tp=np.diag(cm).astype(np.float64)
    precision=tp/np.maximum(cm.sum(axis=0),1)
    recall=tp/np.maximum(cm.sum(axis=1),1)
    f1=2*precision*recall/np.maximum(precision+recall,1e-12)
    return {'accuracy':float(tp.sum()/max(cm.sum(),1)),
            'precision_macro':float(precision.mean()),
            'recall_macro':float(recall.mean()),
            'f1_macro':float(f1.mean())}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--arch',required=True,choices=['custom_cnn','mobilenet_v2'])
    p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--split-csv',type=Path,required=True)
    p.add_argument('--model-path',type=Path,required=True)
    p.add_argument('--results-dir',type=Path,required=True)
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--workers',type=int,default=0)
    p.add_argument('--seed',type=int,default=42)
    args=p.parse_args()
    torch.set_num_threads(min(4,torch.get_num_threads()))
    device='cuda' if torch.cuda.is_available() else 'cpu'
    rows=pd.read_csv(args.split_csv)
    model,payload=load_checkpoint(args.model_path,device)
    datasets={s:WasteDataset(args.data_root,rows[rows.split==s],False,payload['image_size']) for s in ['validation','test']}
    ys=[]; ps=[]; total_loss=0.0; n=0
    lossfn=torch.nn.CrossEntropyLoss(); model.eval()
    with torch.inference_mode():
        for split in ['validation','test']:
            xs=[]; labels=[]
            for i in range(len(datasets[split])):
                x,y=datasets[split][i]; xs.append(x); labels.append(y)
            images=torch.stack(xs); targets=torch.tensor(labels,dtype=torch.long)
            for start in range(0,len(targets),args.batch_size):
                x=images[start:start+args.batch_size].to(device); y=targets[start:start+args.batch_size].to(device)
                scores=model(x); loss=lossfn(scores,y)
                total_loss += float(loss.item())*len(y); n += len(y)
                ys.extend(y.cpu().tolist()); ps.extend(scores.argmax(1).cpu().tolist())
    n_val=len(datasets['validation']); y_val,p_val=ys[:n_val],ps[:n_val]; y_test,p_test=ys[n_val:],ps[n_val:]
    val_metrics=metrics(y_val,p_val); test_metrics=metrics(y_test,p_test)
    args.results_dir.mkdir(parents=True,exist_ok=True)
    cm=confusion_matrix(y_test,p_test,labels=list(range(len(CLASSES))))
    pd.DataFrame(cm,index=CLASSES,columns=CLASSES).to_csv(args.results_dir/f'{args.arch}_confusion_matrix.csv')
    fig,ax=plt.subplots(figsize=(6.5,5.5))
    ConfusionMatrixDisplay(cm,display_labels=CLASSES).plot(ax=ax,cmap='Greens',colorbar=False,xticks_rotation=35)
    ax.set_title(args.arch.replace('_',' ').title()+' - held-out test')
    fig.tight_layout(); fig.savefig(args.results_dir/f'{args.arch}_confusion_matrix.png',dpi=150); plt.close(fig)
    rep=classification_report(y_test,p_test,labels=list(range(len(CLASSES))),target_names=CLASSES,zero_division=0,output_dict=True)
    pd.DataFrame(rep).T.to_csv(args.results_dir/f'{args.arch}_classification_report.csv')
    test_rows=rows[rows.split=='test'].reset_index(drop=True).copy()
    test_rows['predicted']=[CLASSES[i] for i in p_test]
    test_rows.to_csv(args.results_dir/f'{args.arch}_test_predictions.csv',index=False)
    result={'validation_metrics':val_metrics,'test_metrics':test_metrics,
            'combined_eval_loss':total_loss/max(n,1),'evaluation_examples':n,
            'validation_examples':n_val,'test_examples':len(y_test),
            'architecture':args.arch,'device':device,'checkpoint_pretrained':bool(payload.get('pretrained',False))}
    (args.results_dir/f'{args.arch}_metrics.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__': main()

"""End-to-end training, evaluation, visualization and report generation."""
import argparse, json, random, shutil, time, tempfile, subprocess, sys, os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from core import CLASSES, SIZE, ARCHITECTURES, build_model, freeze_backbone, load_checkpoint, classify, gradcam, prepare_image
from data_utils import get_dataset, split_dataset, WasteDataset

BASE=Path(__file__).resolve().parent

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True

def loader(ds,batch,shuffle,seed,workers):
    return DataLoader(ds,batch_size=batch,shuffle=shuffle,num_workers=workers,
                      pin_memory=torch.cuda.is_available(),generator=torch.Generator().manual_seed(seed))

def metrics(y,p):
    # Pure NumPy avoids repeated BLAS/OpenMP thread-pool startup inside every epoch.
    y=np.asarray(y,dtype=np.int64); p=np.asarray(p,dtype=np.int64)
    cm=np.zeros((len(CLASSES),len(CLASSES)),dtype=np.int64)
    np.add.at(cm,(y,p),1)
    tp=np.diag(cm).astype(np.float64)
    precision=tp/np.maximum(cm.sum(axis=0),1)
    recall=tp/np.maximum(cm.sum(axis=1),1)
    f1=2*precision*recall/np.maximum(precision+recall,1e-12)
    return {'accuracy':float(tp.sum()/max(cm.sum(),1)),'precision_macro':float(precision.mean()),'recall_macro':float(recall.mean()),'f1_macro':float(f1.mean())}

def epoch_pass(model,batches,lossfn,device,optimizer=None,frozen=False):
    training=optimizer is not None; model.train(training)
    if training and frozen: model.features.eval()
    total=0.; denominator=0.; labels=[]; preds=[]
    with torch.set_grad_enabled(training):
        for x,y in batches:
            x,y=x.to(device),y.to(device)
            if training: optimizer.zero_grad(set_to_none=True)
            scores=model(x); loss=lossfn(scores,y)
            if training: loss.backward(); optimizer.step()
            mass=float(lossfn.weight[y].sum().item()) if lossfn.weight is not None else len(y)
            total+=loss.item()*mass; denominator+=mass; labels.extend(y.detach().cpu().tolist()); preds.extend(scores.argmax(1).detach().cpu().tolist())
    return total/denominator,metrics(labels,preds),labels,preds

def plot_history(h,path,title):
    df=pd.DataFrame(h); fig,axes=plt.subplots(1,2,figsize=(10,3.8))
    for ax,key,label in zip(axes,['accuracy','loss'],['Training accuracy','Training cross-entropy loss']):
        ax.plot(df.epoch,df['train_'+key],marker='o',label='Training')
        ax.set(xlabel='Epoch',ylabel=label); ax.legend(); ax.grid(alpha=.2)
    fig.suptitle(title+' — training split'); fig.tight_layout(); fig.savefig(path,dpi=150); plt.close(fig)

def train_one(arch,datasets,rows,opts,device,model_dir,result_dir,pretrained=False):
    root=datasets['train'].root
    split_csv=result_dir/'dataset_split.csv'
    if not split_csv.exists(): rows.to_csv(split_csv,index=False)
    epochs=opts.cnn_epochs if arch=='custom_cnn' else opts.mobile_epochs
    worker_cmd=[sys.executable,str(BASE/'train_worker.py'),'--arch',arch,
                '--data-root',str(root),'--split-csv',str(split_csv),
                '--model-dir',str(model_dir),'--results-dir',str(result_dir),
                '--image-size',str(opts.image_size),'--batch-size',str(opts.batch_size),
                '--epochs',str(epochs),'--workers',str(opts.workers),'--seed',str(opts.seed)]
    if pretrained: worker_cmd.append('--pretrained')
    env=os.environ.copy(); env['OMP_NUM_THREADS']='4'; env['MKL_NUM_THREADS']='4'; env['OPENBLAS_NUM_THREADS']='1'
    subprocess.run(worker_cmd,check=True,env=env)
    model_path=model_dir/f'{arch}.pt'
    eval_cmd=[sys.executable,str(BASE/'evaluate_one.py'),'--arch',arch,
              '--data-root',str(root),'--split-csv',str(split_csv),
              '--model-path',str(model_path),'--results-dir',str(result_dir),
              '--batch-size',str(opts.batch_size),'--workers',str(opts.workers),'--seed',str(opts.seed)]
    subprocess.run(eval_cmd,check=True,env=env)
    training=json.loads((result_dir/f'{arch}_training.json').read_text())
    ev=json.loads((result_dir/f'{arch}_metrics.json').read_text())
    val_metrics=ev['validation_metrics']; test_metrics=ev['test_metrics']
    return {**test_metrics,
            'validation_accuracy':val_metrics['accuracy'],
            'validation_precision_macro':val_metrics['precision_macro'],
            'validation_recall_macro':val_metrics['recall_macro'],
            'validation_f1_macro':val_metrics['f1_macro'],
            'combined_eval_loss':float(ev['combined_eval_loss']),
            'best_epoch':training['epochs_run'],'epochs_run':training['epochs_run'],
            'seconds':training['seconds'],'parameters':training['parameters'],
            'pretrained':bool(training['pretrained'])}

def make_samples(root,rows,path,arch,device,size,results):
    model,_=load_checkpoint(path,device)
    test=rows[rows.split=='test']; sample=test.groupby('class',sort=True).head(1)
    samples=results/'sample_images'; samples.mkdir(exist_ok=True)
    fig,axes=plt.subplots(2,len(sample),figsize=(2.4*len(sample),5),squeeze=False)
    for i,(_,row) in enumerate(sample.iterrows()):
        with Image.open(root/row.path) as im: image=prepare_image(im)
        probs=classify(model,image,size,device); k=int(np.argmax(probs)); cam,ok=gradcam(model,image,arch,size,device)
        image.thumbnail((640,640)); image.save(samples/f'{row["class"]}.jpg')
        axes[0,i].imshow(image); axes[0,i].set_title(f'True: {row["class"]}\nPred: {CLASSES[k]} ({probs[k]:.1%})',fontsize=9)
        axes[1,i].imshow(cam); axes[1,i].set_title('Grad-CAM' if ok else 'No positive activation',fontsize=9)
        axes[0,i].axis('off'); axes[1,i].axis('off')
    fig.suptitle('Held-out examples (one per class; not cherry-picked)'); fig.tight_layout(); fig.savefig(results/'sample_predictions_gradcam.png',dpi=150); plt.close(fig)

def run(opts,pretrained=False,real_dataset=True):
    seed_all(opts.seed); torch.set_num_threads(min(4,torch.get_num_threads()))
    device='cuda' if torch.cuda.is_available() else 'cpu'; print('Device:',device,flush=True)
    root=get_dataset(opts.data_dir,opts.dataset_zip); rows,audit=split_dataset(root,opts.seed)
    print('Dataset audit:',json.dumps({k:v for k,v in audit.items() if k!='rejected'},indent=2),flush=True)
    if audit['raw_counts']!=audit['expected_counts']:
        print('WARNING: Local image counts differ from published TrashNet counts. Report records actual counts.',flush=True)
    datasets={s:WasteDataset(root,rows[rows.split==s],s=='train',opts.image_size) for s in ['train','validation','test']}
    out=Path(opts.output_dir).resolve(); out.mkdir(parents=True,exist_ok=True)
    # Stage all outputs. Only publish best_model after BOTH models and reports complete.
    stage=Path(tempfile.mkdtemp(prefix='.training-',dir=out)); md=stage/'models'; rd=stage/'results'; md.mkdir(); rd.mkdir()
    try:
        rows.to_csv(rd/'dataset_split.csv',index=False); (rd/'dataset_audit.json').write_text(json.dumps(audit,indent=2))
        dist=pd.crosstab(rows['class'],rows.split).reindex(CLASSES).reindex(columns=['train','validation','test']); dist.to_csv(rd/'class_distribution.csv')
        ax=dist.plot.bar(stacked=True,figsize=(8,4),rot=0); ax.set(ylabel='Unique usable images',title='Class distribution after deduplication'); ax.figure.tight_layout(); ax.figure.savefig(rd/'class_distribution.png',dpi=150); plt.close(ax.figure)
        all_metrics={arch:train_one(arch,datasets,rows,opts,device,md,rd,pretrained) for arch in ARCHITECTURES}
        selected=max(ARCHITECTURES,key=lambda a:all_metrics[a]['validation_f1_macro'])
        df=pd.DataFrame(all_metrics).T; df.to_csv(rd/'model_comparison.csv',index_label='model')
        ax=df[['accuracy','precision_macro','recall_macro','f1_macro']].plot.bar(figsize=(9,4),rot=0); ax.set(ylim=(0,1),ylabel='Score',title='Held-out test performance (not used for selection)'); ax.legend(loc='lower right',fontsize=8); ax.figure.tight_layout(); ax.figure.savefig(rd/'model_comparison.png',dpi=150); plt.close(ax.figure)
        shutil.copy2(md/f'{selected}.pt',md/'best_model.pt')
        summary={'dataset':'TrashNet','selected_model':selected,'selection_rule':'highest validation macro-F1; test not used for selection','image_size':opts.image_size,'seed':opts.seed,'device':device,'metrics':all_metrics,'dataset_audit':{k:v for k,v in audit.items() if k!='rejected'},'training_config':{'cnn_epochs_max':opts.cnn_epochs,'mobile_epochs_max':opts.mobile_epochs,'batch_size':opts.batch_size,'patience':opts.patience,'optimizer':'AdamW','learning_rate':.001,'weight_decay':.0001,'loss':'class-weighted cross entropy','mobilenet_pretrained':bool(pretrained)},'mobilenet_pretrained':bool(pretrained),'versions':{'torch':str(torch.__version__),'numpy':str(np.__version__),'pandas':str(pd.__version__)},'run_type':'real_dataset_training' if real_dataset else 'synthetic_smoke_test_only'}
        (rd/'summary.json').write_text(json.dumps(summary,indent=2)); make_samples(root,rows,md/'best_model.pt',selected,device,opts.image_size,rd)
        from report import generate_report
        generate_report(stage,summary)
        for sub in ['models','results']:
            target=out/sub; target.mkdir(exist_ok=True)
            for p in (stage/sub).iterdir():
                if p.is_dir():
                    if (target/p.name).exists(): shutil.rmtree(target/p.name)
                    shutil.copytree(p,target/p.name)
                else: shutil.copy2(p,target/p.name)
        print('Completed:',selected,'| outputs:',out,flush=True)
        return summary
    finally: shutil.rmtree(stage,ignore_errors=True)

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=BASE/'data'); p.add_argument('--dataset-zip',type=Path)
    p.add_argument('--output-dir',type=Path,default=BASE); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--cnn-epochs',type=int,default=12); p.add_argument('--mobile-epochs',type=int,default=10)
    p.add_argument('--batch-size',type=int,default=32); p.add_argument('--image-size',type=int,default=SIZE)
    p.add_argument('--patience',type=int,default=4); p.add_argument('--workers',type=int,default=0); p.add_argument('--pretrained-mobilenet',action='store_true',help='Use ImageNet weights (requires network or cached weights)')
    return p

if __name__=='__main__':
    opts=parser().parse_args()
    if min(opts.cnn_epochs,opts.mobile_epochs,opts.batch_size,opts.patience)<1 or opts.image_size<32: raise SystemExit('Invalid training configuration')
    run(opts,pretrained=opts.pretrained_mobilenet,real_dataset=True)

"""Bonus: controlled overfitting experiment with synthetic noisy labels."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['svg.fonttype']='none'
import matplotlib.pyplot as plt
from core import Tensor
from nn import Linear, ReLU, Dropout, Sequential, bce_with_logits
from optim import Adam

ROOT=Path(__file__).resolve().parent


def dataset(seed):
    """Two informative features, 18 nuisance features, 20% noisy training labels."""
    r=np.random.default_rng(seed); x=r.normal(size=(80,20)); xt=r.normal(size=(1000,20))
    y=(x[:,0]+.6*x[:,1]>0).astype(float)[:,None]; yt=(xt[:,0]+.6*xt[:,1]>0).astype(float)[:,None]
    ids=r.choice(len(y),size=16,replace=False); y[ids]=1-y[ids]
    return x,y,xt,yt


def experiment(seed,method,epochs=200):
    """Keep data/model seed and training schedule fixed across treatments."""
    x,y,xt,yt=dataset(seed); r=np.random.default_rng(seed+100)
    x=Tensor(x,False); xt=Tensor(xt,False)
    dropout=.35 if method in ('dropout','both') else 0.
    wd=.02 if method in ('l2','both') else 0.
    model=Sequential(Linear(20,128,'he',r),ReLU(),Dropout(dropout,np.random.default_rng(seed+200)),Linear(128,1,'xavier',r))
    opt=Adam(model.parameters(),lr=.01,weight_decay=wd)
    h=[]
    for ep in range(epochs+1):
        model.eval(); train_logits=model(x); test_logits=model(xt)
        h.append([float(bce_with_logits(train_logits,y).data),float(bce_with_logits(test_logits,yt).data),float(np.mean((train_logits.data>=0)==y)),float(np.mean((test_logits.data>=0)==yt))])
        if ep<epochs:
            model.train(); opt.zero_grad(); loss=bce_with_logits(model(x),y); loss.backward(); opt.step()
    return np.asarray(h)


def main():
    """Report actual results over three fixed independent seeds, not guaranteed gains."""
    methods=['baseline','l2','dropout','both']; seeds=[42,43,44]; all_results={m:np.stack([experiment(s,m) for s in seeds]) for m in methods}
    (ROOT/'figures').mkdir(exist_ok=True)
    (ROOT/'logs').mkdir(exist_ok=True)
    curves = [np.arange(all_results["baseline"].shape[1])] + [a.mean(axis=0)[:,1] for a in all_results.values()]
    np.savetxt(ROOT/'logs'/'regularization_curves.csv', np.column_stack(curves), fmt='%.6f', delimiter=',',
               header='epoch,baseline_test_bce,l2_test_bce,dropout_test_bce,both_test_bce', comments='')
    for m,a in all_results.items():
        v=a[:,-1,:]; print(f'{m:8s}: train loss={v[:,0].mean():.4f}, test loss={v[:,1].mean():.4f}, train acc={v[:,2].mean():.2%}, test acc={v[:,3].mean():.2%} (seeds={seeds})')
    for m,a in all_results.items(): plt.plot(a.mean(axis=0)[:,1],label=m,lw=2)
    plt.xlabel('Epoch'); plt.ylabel('Held-out BCE'); plt.title('Synthetic noisy-label regularization experiment'); plt.legend(); plt.grid(alpha=.25); plt.tight_layout(); plt.savefig(ROOT/'figures'/'regularization_comparison.png',dpi=160); plt.savefig(ROOT/'figures'/'regularization_comparison.svg'); plt.close()
    (ROOT/'logs'/'regularization_results.json').write_text(json.dumps({'seeds':seeds,'columns':['train_loss','test_loss','train_acc','test_acc'],'results':{k:v.tolist() for k,v in all_results.items()}},indent=2))


if __name__=='__main__': main()

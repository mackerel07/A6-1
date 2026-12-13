"""Required XOR learning and Zero/Random/He comparison, one full batch per epoch."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['svg.fonttype']='none'
import matplotlib.pyplot as plt
from nn import Linear, ReLU, Sequential, bce_with_logits
from core import Tensor
from core.tensor import stable_sigmoid
from optim import Adam, SGD

ROOT=Path(__file__).resolve().parent
X=np.array([[0,0],[0,1],[1,0],[1,1]],dtype=float)
Y=np.array([[0],[1],[1],[0]],dtype=float)


def experiment(init,seed=42,epochs=100,lr=.05,hidden=16,optimizer='adam'):
    """Keep architecture, seed, full-batch schedule and optimizer constant."""
    rng=np.random.default_rng(seed)
    model=Sequential(Linear(2,hidden,init,rng),ReLU(),Linear(hidden,1,init,rng))
    opt=(Adam if optimizer=='adam' else SGD)(model.parameters(),lr=lr)
    losses=[]; acc=[]
    x=Tensor(X,False)
    for epoch in range(epochs+1):
        opt.zero_grad()
        logits=model(x); loss=bce_with_logits(logits,Y)
        losses.append(float(loss.data)); acc.append(float(np.mean((logits.data>=0)==Y)))
        if epoch<epochs: loss.backward(); opt.step()
    probs=stable_sigmoid(model(x).data).ravel()
    return {'loss':losses,'accuracy':acc,'probabilities':probs.tolist()}


def main():
    """Generate and verify the actual experiment outputs."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--init', choices=['zero','random','he','xavier'],
                        help='Run one initialization without replacing comparison artifacts')
    args = parser.parse_args()
    (ROOT/'figures').mkdir(exist_ok=True); (ROOT/'logs').mkdir(exist_ok=True)
    config={'seed':42,'epochs':100,'lr':.05,'hidden':16,'optimizer':'adam','batch_size':4}
    methods = [args.init] if args.init else ['zero','random','he']
    results={m:experiment(m,**{k:v for k,v in config.items() if k!='batch_size'}) for m in methods}
    for name,r in results.items():
        first=next((i for i,(l,a) in enumerate(zip(r['loss'],r['accuracy'])) if l<.1 or a>=.95),None)
        print(f'{name:6s}: epoch0={r["loss"][0]:.6f}, epoch5={r["loss"][5]:.6f}, epoch50={r["loss"][50]:.6f}, epoch100={r["loss"][100]:.6f}, accuracy={r["accuracy"][100]:.2%}, first success={first}, p={np.round(r["probabilities"],4)}')
    if args.init:
        if args.init == 'zero':
            np.testing.assert_allclose(results['zero']['loss'], np.log(2), rtol=0, atol=1e-12)
            print('PASS: Zero loss unchanged throughout all 100 updates.')
        return
    curves = [np.arange(config['epochs']+1)] + [results[m][k] for k in ('loss','accuracy') for m in methods]
    np.savetxt(ROOT/'logs'/'xor_curves.csv', np.column_stack(curves), fmt='%.8f', delimiter=',',
               header='epoch,zero_loss,random_loss,he_loss,zero_accuracy,random_accuracy,he_accuracy', comments='')
    zero=results['zero']; he=results['he']
    assert abs(zero['loss'][50]-zero['loss'][0])<1e-12
    assert any(l<.1 or a>=.95 for l,a in zip(he['loss'],he['accuracy']))
    print('PASS: Zero stagnates at 50 epochs; He succeeds within 100 epochs.')
    for m,r in results.items(): plt.plot(range(config['epochs']+1),r['loss'],label=m.title(),lw=2)
    plt.xlabel('Epoch'); plt.ylabel('Mean BCE loss'); plt.title('XOR initialization comparison (same Adam settings)'); plt.legend(); plt.grid(alpha=.25); plt.tight_layout(); plt.savefig(ROOT/'figures'/'initialization_comparison.png',dpi=160); plt.savefig(ROOT/'figures'/'initialization_comparison.svg'); plt.close()
    (ROOT/'logs'/'xor_results.json').write_text(json.dumps({'config':config,'results':results},indent=2))


if __name__=='__main__': main()

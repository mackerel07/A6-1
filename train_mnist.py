"""Train the custom MLP on genuine MNIST using a direct parser."""
import argparse
import json
from time import perf_counter
from pathlib import Path
import numpy as np
from core import Tensor
from nn import Sequential, Linear, ReLU, cross_entropy_with_logits
from optim import Adam, SGD
from data_loader import load_mnist, read_csv, batches

ROOT=Path(__file__).resolve().parent


def train(xtr,ytr,xte,yte,epochs=1,batch_size=128,lr=.001,hidden=128,seed=42,optimizer='adam'):
    """Use only the custom framework; evaluate held-out data after each epoch."""
    rng=np.random.default_rng(seed)
    model=Sequential(Linear(784,hidden,'he',rng),ReLU(),Linear(hidden,10,'xavier',rng))
    opt=(Adam if optimizer=='adam' else SGD)(model.parameters(),lr=lr)
    history=[]
    for ep in range(1,epochs+1):
        start = perf_counter()
        batch_losses = []
        model.train(); total=0.; n=0
        for x,y in batches(xtr,ytr,batch_size,rng):
            opt.zero_grad(); out=model(Tensor(x,False)); loss=cross_entropy_with_logits(out,y)
            loss.backward(); opt.step(); total+=float(loss.data)*len(y); n+=len(y)
            batch_losses.append(float(loss.data))
        train_seconds = perf_counter() - start
        start = perf_counter()
        model.eval()
        correct = 0
        test_total = 0.
        for x, y in batches(xte, yte, 512, shuffle=False):
            logits = model(Tensor(x, False))
            test_total += float(cross_entropy_with_logits(logits, y).data) * len(y)
            correct += int(np.sum(logits.data.argmax(axis=1) == y))
        acc = correct / len(yte)
        test_loss = test_total / len(yte)
        test_seconds = perf_counter() - start
        history.append(dict(epoch=ep, train_loss=total/n, test_loss=test_loss,
                            test_accuracy=acc, correct=correct, train_seconds=train_seconds,
                            test_seconds=test_seconds, batch_losses=batch_losses))
        print(f'Epoch {ep}: steps={len(batch_losses)}, train loss={total/n:.6f}, '
              f'test loss={test_loss:.6f}, test accuracy={correct}/{len(yte)} ({acc:.2%})')
        print(f'Train={train_seconds:.4f}s, test={test_seconds:.4f}s', flush=True)
    return history


def plot_history(history, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    losses = np.concatenate([row['batch_losses'] for row in history])
    steps = np.arange(1, len(losses) + 1)
    window = min(20, len(losses))
    smooth = np.convolve(losses, np.ones(window)/window, mode='valid')
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(steps, losses, color='#8dacc4', lw=1, label='Mini-batch CE')
    ax.plot(steps[window-1:], smooth, color='#005b56', lw=2, label=f'{window}-step trailing mean')
    ax.set(xlabel='Optimizer step', ylabel='Mean cross-entropy', title='MNIST training loss')
    ax.set_ylim(bottom=0)
    ax.grid(alpha=.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    """CLI; mark results as real MNIST only after actual input is read."""
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,default=ROOT/'data'); p.add_argument('--download',action='store_true')
    p.add_argument('--train-csv',type=Path); p.add_argument('--test-csv',type=Path)
    p.add_argument('--epochs',type=int,default=1); p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--lr',type=float,default=.001); p.add_argument('--hidden',type=int,default=128); p.add_argument('--seed',type=int,default=42); p.add_argument('--optimizer',choices=['adam','sgd'],default='adam')
    args=p.parse_args()
    if (args.train_csv is None)!=(args.test_csv is None): p.error('Both CSV paths are required')
    if args.epochs<1 or args.batch_size<1: p.error('Positive epochs and batch size required')
    start = perf_counter()
    if args.train_csv:
        if args.train_csv.samefile(args.test_csv):
            p.error('Train and test CSV must be separate files')
        xtr,ytr=read_csv(args.train_csv); xte,yte=read_csv(args.test_csv)
    else: xtr,ytr,xte,yte=load_mnist(args.data,args.download)
    config={k:getattr(args,k) for k in ('epochs','batch_size','lr','hidden','seed','optimizer')}
    print(f'Train={len(xtr)}, test={len(xte)}; config={config}')
    history=train(xtr,ytr,xte,yte,**config)
    elapsed = perf_counter() - start
    print(f'Load + train + evaluation={elapsed:.4f}s (excludes plotting)')
    passed=history[0]['test_accuracy']>=.8
    print(f'1-epoch 80% target: {"PASS" if passed else "FAIL"}')
    (ROOT/'logs').mkdir(exist_ok=True)
    (ROOT/'figures').mkdir(exist_ok=True)
    stem = 'csv' if args.train_csv else 'mnist'
    plot_history(history, ROOT/'figures'/f'{stem}_loss.png')
    (ROOT/'logs'/f'{stem}_results.json').write_text(json.dumps({'config':config,'elapsed_seconds':elapsed,'n_train':len(xtr),'n_test':len(xte),'history':history,'passed':passed},indent=2))
    if not passed: raise SystemExit(1)


if __name__=='__main__': main()

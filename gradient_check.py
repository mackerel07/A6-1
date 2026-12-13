"""Central-difference verification of primitives, layers and a complete model."""
import numpy as np
from core import Tensor
from nn import (Linear, ReLU, Sigmoid, Softmax, Tanh, LeakyReLU, ELU,
                Dropout, Sequential, mse, bce_with_logits, cross_entropy_with_logits)

EPS=1e-5
TOL=1e-7
NEAR_ZERO=1e-6
ABS_TOL=1e-9


def check(name, make_loss, params):
    """Check every coordinate; exact zero/zero is 0 and near-zero also checks absolute error."""
    for p in params: p.zero_grad()
    loss=make_loss(); assert loss.data.size==1
    loss.backward()
    maximum=0.; max_abs=0.; near=0; count=0
    for p in params:
        analytic=p.grad.copy()
        for idx in np.ndindex(p.shape):
            v=p.data[idx].copy()
            try:
                p.data[idx]=v+EPS; plus=float(make_loss().data)
                p.data[idx]=v-EPS; minus=float(make_loss().data)
            finally:
                p.data[idx]=v
            numerical=(plus-minus)/(2*EPS)
            a=float(analytic[idx]); diff=abs(a-numerical); denom=abs(a)+abs(numerical)
            assert np.isfinite(diff), f'{name}: nonfinite at {idx}'
            max_abs=max(max_abs,diff); count+=1
            if denom<NEAR_ZERO:
                near+=1
                assert diff<ABS_TOL, f'{name}: near-zero absolute diff {diff:.3e}'
            rel=0. if denom==0 else diff/denom
            maximum=max(maximum,rel)
            assert rel<TOL, f'{name}: {idx}, analytic={a}, numerical={numerical}, relative diff={rel:.3e}'
    print(f'[PASS] {name:24s} n={count:3d} max_rel={maximum:.3e} max_abs={max_abs:.3e} near_zero={near}')
    return maximum,count,near


def run():
    """Deterministic checks, non-kink activation inputs, nonuniform output seeds."""
    if not __debug__:
        raise RuntimeError('Run without -O so all numerical assertions are active.')
    results=[]
    def run_check(*args): results.append(check(*args))
    a=Tensor([[.8,1.4],[2.1,.6]]); b=Tensor([[1.1,.7],[1.3,1.9]])
    for name, op in [('add',lambda:a+b),('sub',lambda:a-b),('mul',lambda:a*b),('div',lambda:a/b),('reverse sub/div',lambda:3/a-2*b),('matmul',lambda:a@b)]:
        run_check(name,lambda op=op:(op()*[[.3,-.2],[.7,.4]]).sum(),[a,b])
    a=Tensor([2.,3.]); w=Tensor([3.,4.]);
    def shared():
        c=a*w; return (c*(c+a)+a*a).sum()
    run_check('shared paths',shared,[a,w])
    a=Tensor(np.arange(12).reshape(2,2,3)/10+.5); b=Tensor([[.8,1.1,1.3]])
    run_check('broadcast add/mul/div',lambda:((a+b)*a/b).sum(),[a,b])
    a=Tensor([[.3,.8,1.2],[.6,.9,1.5]]); b=Tensor(1.3)
    run_check('scalar broadcast',lambda:((a+b)*b).mean(),[a,b])
    a=Tensor([.4,1.3,.9]); b=Tensor([[.5,.8],[1.2,.6],[.4,1.6]])
    run_check('vector @ matrix',lambda:((a@b)*[.6,.2]).sum(),[a,b])
    a=Tensor([[.4,.8],[1.2,.6]]); b=Tensor([.6,1.1])
    run_check('matrix @ vector',lambda:((a@b)*[.6,.2]).sum(),[a,b])
    run_check('vector dot',lambda:(b@b),[b])
    a=Tensor(np.arange(12).reshape(2,2,3)/10+.3); b=Tensor(np.arange(6).reshape(3,2)/10+.6)
    run_check('batched matmul',lambda:((a@b)*.3).sum(),[a,b])
    run_check('sum/mean/reshape',lambda:((a.sum(axis=(0,2))**2).mean()+a.reshape(3,4).mean()),[a])
    a=Tensor([[.7,1.2],[.9,1.6]])
    run_check('exp/log/pow',lambda:(a.exp()+a.log()+a**3).mean(),[a])
    x=Tensor([[-1.2,.7,1.4],[.4,-.8,1.1]]); g=np.array([[.7,-.4,1.3],[-.8,.2,.6]])
    for layer in [ReLU(),Sigmoid(),Softmax(),Tanh(),LeakyReLU(.1),ELU(.8)]:
        run_check(type(layer).__name__,lambda layer=layer:(layer(x)*g).sum(),[x])
    run_check('Softmax(axis=0)',lambda:(Softmax(0)(x)*g).sum(),[x])
    # Fresh identically seeded dropout each evaluation => same fixed mask.
    run_check('Dropout fixed mask',lambda:(Dropout(.3,np.random.default_rng(6))(x)*g).sum(),[x])
    layer=Linear(3,2,'xavier',np.random.default_rng(42))
    run_check('Linear input/W/b',lambda:(layer(x)*[[.5,.7],[-.3,.2]]).sum(),[x,*layer.parameters()])
    run_check('MSE',lambda:mse(x,[[.2,.1,.5],[.1,.2,.3]]),[x])
    run_check('BCE logits',lambda:bce_with_logits(x,[[0,1,0],[1,0,1]]),[x])
    run_check('CE logits',lambda:cross_entropy_with_logits(x,np.array([2,0])),[x])
    model=Sequential(Linear(3,4,'he',np.random.default_rng(7)),ReLU(),Linear(4,2,'xavier',np.random.default_rng(8)))
    run_check('MLP end-to-end',lambda:cross_entropy_with_logits(model(x),np.array([1,0])),[x,*model.parameters()])
    print(f'All {len(results)} checks passed; {sum(r[1] for r in results)} coordinates; maximum relative difference {max(r[0] for r in results):.3e}; near-zero additional abs checks {sum(r[2] for r in results)}')


if __name__=='__main__': run()

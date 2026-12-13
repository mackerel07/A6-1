"""Independent regression tests: optimizers, accumulation, initialization, parsing."""
import tempfile
from pathlib import Path
import gzip
import struct
import numpy as np
from core import Tensor
from nn import Linear, Dropout, initialize
from nn.losses import cross_entropy_with_logits, bce_with_logits
from optim import SGD, Adam
from data_loader import read_images, read_labels, read_csv, batches
from train_mnist import train


def main():
    """Test non-gradient-check concerns; synthetic MNIST-shaped smoke only."""
    x=Tensor(2.); w=Tensor(3.); a=x*w; loss=a*(a+x); loss.backward()
    np.testing.assert_allclose([x.grad,w.grad],[48,28]); loss.backward()
    np.testing.assert_allclose([x.grad,w.grad],[96,56]); x.zero_grad(); w.zero_grad(); loss.backward(); np.testing.assert_allclose([x.grad,w.grad],[48,28]); print('PASS shared node / repeated backward / leaf accumulation')
    # Multi-output backward seed.
    a=Tensor([2.,3.]); (a*a).backward(np.array([2.,4.])); np.testing.assert_allclose(a.grad,[8,24]); print('PASS non-scalar upstream gradient')
    p=Tensor([1.,2.]); p.grad[:]=[.2,-.4]; SGD([p],lr=.1).step(); np.testing.assert_allclose(p.data,[.98,2.04]); print('PASS SGD')
    p=Tensor([1.,2.]); p.grad[:]=[.2,-.4]; opt=Adam([p],lr=.1); opt.step(); np.testing.assert_allclose(p.data,[.9,2.1],atol=1e-7)
    p.grad[:]=[-.1,.2]; opt.step()
    m=.9*np.array([.02,-.04])+.1*np.array([-.1,.2]); s=.999*np.array([.00004,.00016])+.001*np.array([.01,.04]); expected=np.array([.9,2.1])-.1*(m/(1-.9**2))/(np.sqrt(s/(1-.999**2))+1e-8)
    np.testing.assert_allclose(p.data,expected,atol=1e-7); print('PASS Adam two steps / moments / bias correction')
    p=Tensor([1.,2.]); SGD([p],lr=.1,weight_decay=.5).step(); np.testing.assert_allclose(p.data,[.95,1.9]); print('PASS L2 coupled weight decay')
    for method,target in [('zero',0),('random',1),('he',2/400),('xavier',2/800)]:
        w=initialize(400,400,method,np.random.default_rng(42)); np.testing.assert_allclose(w.var(),target,rtol=.025,atol=1e-12)
    print('PASS four initialization variances')
    d=Dropout(.25,np.random.default_rng(42)); x=Tensor(np.ones(10000)); y=d(x); y.sum().backward(); np.testing.assert_allclose(x.grad,y.data)
    assert abs(y.data.mean()-1)<.04; assert set(np.unique(y.data))=={0,1/.75}; assert d.eval()(x) is x; print('PASS inverted Dropout forward/backward/eval')
    logits=Tensor([[1000.,-1000.,0.],[-1000.,1000.,0.]]); loss=cross_entropy_with_logits(logits,np.array([0,1])); loss.backward(); assert np.isfinite(loss.data) and np.isfinite(logits.grad).all(); assert np.isfinite(bce_with_logits(Tensor([1000.,-1000.]),[0,1]).data); print('PASS stable losses at extreme logits')
    with tempfile.TemporaryDirectory() as td:
        td=Path(td); raw=np.arange(2*784,dtype=np.int64).astype(np.uint8).reshape(2,784)
        (td/'images').write_bytes(struct.pack('>IIII',2051,2,28,28)+raw.tobytes())
        with gzip.open(td/'labels.gz','wb') as f: f.write(struct.pack('>II',2049,2)+bytes([2,7]))
        x=read_images(td/'images'); y=read_labels(td/'labels.gz'); np.testing.assert_allclose(x,raw/255); np.testing.assert_array_equal(y,[2,7])
        np.savetxt(td/'a.csv',np.column_stack((y,raw)),delimiter=',',fmt='%d',header='label,'+','.join(f'p{i}' for i in range(784)),comments='')
        x2,y2=read_csv(td/'a.csv'); np.testing.assert_allclose(x,x2); np.testing.assert_array_equal(y,y2)
        chunks=list(batches(np.arange(10),np.arange(10),3,shuffle=False)); assert [len(z[0]) for z in chunks]==[3,3,3,1]
    print('PASS IDX/gzip/CSV parser and mini-batch last remainder')
    # Deliberately synthetic: tests end-to-end pipeline, NOT MNIST accuracy.
    rng=np.random.default_rng(42); labels=np.arange(10).repeat(24); a=np.zeros((len(labels),784)); a[np.arange(len(a)),labels]=1.; a+=rng.normal(0,.02,a.shape)
    test_labels=np.arange(10).repeat(4); test=np.zeros((len(test_labels),784)); test[np.arange(len(test)),test_labels]=1.; test+=rng.normal(0,.02,test.shape)
    print('Synthetic MNIST-shaped smoke (NOT real MNIST):')
    h=train(a,labels,test,test_labels,epochs=2,batch_size=32,lr=.03,hidden=32); assert np.isfinite(h[-1]['train_loss']); print('PASS synthetic MLP training pipeline')


if __name__=='__main__': main()

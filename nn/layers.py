"""Layer abstractions and initialization strategies."""
import numpy as np
from core import Tensor


def initialize(n_in, n_out, method, rng):
    """Sample from the PDF's normal distributions (second parameter here: std)."""
    shape=(n_in,n_out)
    if method=='zero': return np.zeros(shape)
    scales={'random':1.,'he':np.sqrt(2/n_in),'xavier':np.sqrt(2/(n_in+n_out))}
    if method not in scales: raise ValueError(f'Unknown initialization {method}')
    return rng.standard_normal(shape)*scales[method]


class Module:
    """Callable layer with parameter and train/eval interfaces."""
    def __call__(self,x): return self.forward(x)
    def parameters(self): return []
    def train(self): self.training=True; return self
    def eval(self): self.training=False; return self


class Linear(Module):
    """Affine layer with row-batch convention X @ W + b."""
    def __init__(self,n_in,n_out,init='he',rng=None):
        rng=np.random.default_rng() if rng is None else rng
        self.W=Tensor(initialize(n_in,n_out,init,rng)); self.b=Tensor(np.zeros(n_out))
    def forward(self,x): return Tensor.as_tensor(x)@self.W+self.b
    def parameters(self): return [self.W,self.b]


class ReLU(Module):
    """Rectified linear activation."""
    def forward(self,x): return Tensor.as_tensor(x).relu()


class Sigmoid(Module):
    """Logistic activation."""
    def forward(self,x): return Tensor.as_tensor(x).sigmoid()


class Softmax(Module):
    """Class-axis softmax."""
    def __init__(self,axis=-1): self.axis=axis
    def forward(self,x): return Tensor.as_tensor(x).softmax(self.axis)


class Tanh(Module):
    """Hyperbolic tangent (bonus)."""
    def forward(self,x): return Tensor.as_tensor(x).tanh()


class LeakyReLU(Module):
    """Leaky ReLU (bonus)."""
    def __init__(self,alpha=.01): self.alpha=alpha
    def forward(self,x): return Tensor.as_tensor(x).leaky_relu(self.alpha)


class ELU(Module):
    """Exponential linear unit (bonus)."""
    def __init__(self,alpha=1.): self.alpha=alpha
    def forward(self,x): return Tensor.as_tensor(x).elu(self.alpha)


class Dropout(Module):
    """Inverted dropout: mask/(1-p) during training; identity in eval."""
    def __init__(self,p=.5,rng=None):
        if not 0<=p<1: raise ValueError('p must be in [0,1)')
        self.p=p; self.training=True; self.rng=np.random.default_rng() if rng is None else rng
    def forward(self,x):
        x=Tensor.as_tensor(x)
        if not self.training or self.p==0: return x
        mask=(self.rng.random(x.shape)>=self.p)/(1-self.p)
        return x*mask


class Sequential(Module):
    """Compose layers and expose all learnable tensors to an optimizer."""
    def __init__(self,*layers): self.layers=layers; self.training=True
    def forward(self,x):
        for layer in self.layers: x=layer(x)
        return x
    def parameters(self):
        # Identity deduplication also supports shared layers.
        return list(dict.fromkeys(p for layer in self.layers for p in layer.parameters()))
    def train(self):
        self.training=True
        for layer in self.layers: layer.train()
        return self
    def eval(self):
        self.training=False
        for layer in self.layers: layer.eval()
        return self

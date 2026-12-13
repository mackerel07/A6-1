"""SGD and Adam with optional coupled L2 regularization."""
import numpy as np


class SGD:
    """Basic SGD. weight_decay adds lambda*W (coupled L2)."""
    def __init__(self,params,lr=.01,weight_decay=0.):
        self.params=list(dict.fromkeys(params)); self.lr=lr; self.weight_decay=weight_decay
    def zero_grad(self):
        for p in self.params: p.zero_grad()
    def step(self):
        for p in self.params: p.data -= self.lr*(p.grad+self.weight_decay*p.data)


class Adam(SGD):
    """Adam with per-parameter first/second moments and bias correction.

    Optional weight_decay is coupled L2, not decoupled AdamW.
    """
    def __init__(self,params,lr=.001,beta1=.9,beta2=.999,eps=1e-8,weight_decay=0.):
        super().__init__(params,lr,weight_decay)
        self.beta1=beta1; self.beta2=beta2; self.eps=eps; self.t=0
        self.m=[np.zeros_like(p.data) for p in self.params]
        self.s=[np.zeros_like(p.data) for p in self.params]
    def step(self):
        self.t+=1
        for i,p in enumerate(self.params):
            g=p.grad+self.weight_decay*p.data
            self.m[i]=self.beta1*self.m[i]+(1-self.beta1)*g
            self.s[i]=self.beta2*self.s[i]+(1-self.beta2)*g*g
            mh=self.m[i]/(1-self.beta1**self.t); sh=self.s[i]/(1-self.beta2**self.t)
            p.data-=self.lr*mh/(np.sqrt(sh)+self.eps)

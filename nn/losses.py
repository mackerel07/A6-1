"""Stable mean losses; fused logits variants avoid log(0) and saturation."""
import numpy as np
from core import Tensor
from core.tensor import stable_sigmoid


def mse(pred,target):
    """Mean squared error."""
    return ((Tensor.as_tensor(pred)-target)**2).mean()


def bce_with_logits(logits,target):
    """Stable binary cross entropy, derivative (sigmoid(z)-y)/N."""
    z=Tensor.as_tensor(logits); y=np.asarray(target,dtype=float)
    if z.shape != y.shape: raise ValueError('Target/logit shape mismatch')
    d=z.data; val=np.logaddexp(0,d)-y*d
    grad=(stable_sigmoid(d)-y)/d.size
    return Tensor._result(val.mean(),(z,),'bce_logits',lambda g:(g*grad,))


def cross_entropy_with_logits(logits, labels):
    """Batch-mean categorical CE; labels are integer class indices."""
    z=Tensor.as_tensor(logits); y=np.asarray(labels)
    if z.data.ndim!=2 or y.shape!=(z.shape[0],) or not np.issubdtype(y.dtype,np.integer):
        raise ValueError('Expected logits (batch, classes) and integer labels (batch,)')
    if np.any(y<0) or np.any(y>=z.shape[1]): raise ValueError('Class index out of range')
    shifted=z.data-z.data.max(axis=1,keepdims=True); exp=np.exp(shifted); sums=exp.sum(axis=1,keepdims=True)
    n=len(y); val=(np.log(sums[:,0])-shifted[np.arange(n),y]).mean()
    grad=exp/sums; grad[np.arange(n),y]-=1; grad/=n
    return Tensor._result(val,(z,),'ce_logits',lambda g:(g*grad,))

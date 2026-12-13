"""Small NumPy reverse-mode autodiff engine (float64, first derivatives)."""
import numpy as np


def unbroadcast(grad, shape):
    """Sum broadcast dimensions, restoring the operand's original shape."""
    g = np.asarray(grad, dtype=np.float64)
    while g.ndim > len(shape):
        g = g.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and g.shape[axis] != 1:
            g = g.sum(axis=axis, keepdims=True)
    return g.reshape(shape)


class Tensor:
    """Data, gradient, predecessor links and local vector-Jacobian product."""
    __array_priority__ = 1000

    def __init__(self, data, requires_grad=True, _prev=(), _op='leaf'):
        self.data = np.array(data, dtype=np.float64, copy=True)
        self.grad = np.zeros_like(self.data)
        self.requires_grad = requires_grad
        self._prev = tuple(_prev)
        self._op = _op
        self._backward = lambda: None

    @property
    def shape(self):
        return self.data.shape

    def __repr__(self):
        return f'Tensor(data={self.data!r}, requires_grad={self.requires_grad})'

    @staticmethod
    def as_tensor(value):
        """Wrap literals as constant tensors; retain existing Tensor identity."""
        return value if isinstance(value, Tensor) else Tensor(value, False)

    @staticmethod
    def _result(data, parents, op, vjp):
        """Record a forward node and its local reverse rule without executing it."""
        out = Tensor(data, any(p.requires_grad for p in parents), parents, op)
        def backward():
            for parent, g in zip(parents, vjp(out.grad)):
                if parent.requires_grad:
                    parent.grad += unbroadcast(g, parent.shape)
        out._backward = backward
        return out

    def backward(self, grad=None):
        """Reverse topological traversal. Leaf grads accumulate; intermediates reset.

        Non-scalar outputs require an explicit upstream seed of matching shape.
        A fresh forward graph must be made after parameters are updated.
        """
        if not self.requires_grad:
            return
        if grad is None:
            if self.data.size != 1:
                raise ValueError('Non-scalar backward requires an explicit gradient.')
            seed = np.ones_like(self.data)
        else:
            seed = np.asarray(grad, dtype=np.float64)
            if seed.shape != self.shape:
                raise ValueError('Gradient seed shape does not match output.')
        topo, seen = [], set()
        # Iterative DFS: postorder, identity-based deduplication.
        stack = [(self, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                topo.append(node)
            elif node not in seen:
                seen.add(node)
                stack.append((node, True))
                stack.extend((p, False) for p in reversed(node._prev))
        for node in topo:
            if node._prev:
                node.grad.fill(0)
        self.grad += seed
        for node in reversed(topo):
            if node.requires_grad:
                node._backward()

    def zero_grad(self):
        """Reset this gradient in place."""
        self.grad.fill(0)

    def __add__(self, other):
        b = self.as_tensor(other)
        return self._result(self.data+b.data, (self,b), 'add', lambda g:(g,g))
    __radd__ = __add__

    def __neg__(self):
        return self._result(-self.data,(self,), 'neg',lambda g:(-g,))

    def __sub__(self, other):
        b = self.as_tensor(other)
        return self._result(self.data-b.data,(self,b),'sub',lambda g:(g,-g))

    def __rsub__(self, other):
        return self.as_tensor(other)-self

    def __mul__(self, other):
        b = self.as_tensor(other)
        a0,b0 = self.data.copy(),b.data.copy()
        return self._result(a0*b0,(self,b),'mul',lambda g:(g*b0,g*a0))
    __rmul__ = __mul__

    def __truediv__(self, other):
        b = self.as_tensor(other)
        a0,b0 = self.data.copy(),b.data.copy()
        return self._result(a0/b0,(self,b),'div',lambda g:(g/b0,-g*a0/b0**2))

    def __rtruediv__(self, other):
        return self.as_tensor(other)/self

    def __pow__(self, power):
        """Scalar exponent power."""
        if not np.isscalar(power):
            raise TypeError('Only scalar powers are supported')
        a0 = self.data.copy()
        if power == 0:
            # Constant even at x=0 under NumPy's x**0 convention.
            return self._result(a0**0, (self,), 'pow', lambda g: (np.zeros_like(a0),))
        return self._result(a0**power,(self,),'pow',lambda g:(g*power*a0**(power-1),))

    def __matmul__(self, other):
        """MatMul VJP, including 1-D inputs and broadcast batch dimensions."""
        b = self.as_tensor(other)
        a0,b0 = self.data.copy(),b.data.copy()
        if a0.ndim == 0 or b0.ndim == 0:
            raise ValueError('matmul requires operands with ndim >= 1')
        a1 = a0[np.newaxis,:] if a0.ndim==1 else a0
        b1 = b0[:,np.newaxis] if b0.ndim==1 else b0
        def vjp(g):
            if a0.ndim==1 and b0.ndim==1:
                g = np.asarray(g).reshape(1,1)
            elif a0.ndim==1:
                g = np.expand_dims(g,-2)
            elif b0.ndim==1:
                g = np.expand_dims(g,-1)
            da = g @ np.swapaxes(b1,-1,-2)
            db = np.swapaxes(a1,-1,-2) @ g
            if a0.ndim==1: da=np.squeeze(da,-2)
            if b0.ndim==1: db=np.squeeze(db,-1)
            return da, db
        return self._result(a0@b0,(self,b),'matmul',vjp)

    def __rmatmul__(self, other):
        return self.as_tensor(other)@self

    def sum(self, axis=None, keepdims=False):
        """Sum with a broadcasted gradient to each contributing element."""
        def vjp(g):
            if self.data.ndim and axis is not None and not keepdims:
                axes = (axis,) if isinstance(axis,(int,np.integer)) else axis
                for i in sorted(a % self.data.ndim for a in axes):
                    g=np.expand_dims(g,i)
            return (np.broadcast_to(g,self.shape),)
        return self._result(self.data.sum(axis=axis,keepdims=keepdims),(self,),'sum',vjp)

    def mean(self, axis=None, keepdims=False):
        """Average; divide the sum by the number of reduced elements."""
        axes = (axis,) if isinstance(axis,(int,np.integer)) else axis
        n = self.data.size if axis is None else int(np.prod([self.shape[i] for i in axes]))
        return self.sum(axis,keepdims)/n

    def reshape(self, *shape):
        """Reshape with an inverse reshape in backward."""
        return self._result(self.data.reshape(*shape),(self,),'reshape',lambda g:(g.reshape(self.shape),))

    def exp(self):
        """Exponential derivative exp(x)."""
        p=np.exp(self.data)
        return self._result(p,(self,),'exp',lambda g:(g*p,))

    def log(self):
        """Natural log derivative 1/x, for positive inputs."""
        a=self.data.copy()
        return self._result(np.log(a),(self,),'log',lambda g:(g/a,))

    def relu(self):
        """ReLU with the convention derivative(0)=0."""
        mask=self.data>0
        return self._result(np.maximum(self.data,0),(self,),'relu',lambda g:(g*mask,))

    def sigmoid(self):
        """Overflow-safe sigmoid."""
        p=stable_sigmoid(self.data)
        return self._result(p,(self,),'sigmoid',lambda g:(g*p*(1-p),))

    def softmax(self, axis=-1):
        """Stable softmax and general VJP J^T g, without materializing J."""
        e=np.exp(self.data-self.data.max(axis=axis,keepdims=True))
        p=e/e.sum(axis=axis,keepdims=True)
        return self._result(p,(self,),'softmax',lambda g:(p*(g-(g*p).sum(axis=axis,keepdims=True)),))

    def tanh(self):
        """Tanh derivative 1 - tanh(x)^2."""
        p=np.tanh(self.data)
        return self._result(p,(self,),'tanh',lambda g:(g*(1-p*p),))

    def leaky_relu(self, alpha=0.01):
        """Leaky ReLU; derivative alpha at x=0 by convention."""
        mask=self.data>0
        return self._result(np.where(mask,self.data,alpha*self.data),(self,),'leaky_relu',lambda g:(g*np.where(mask,1.,alpha),))

    def elu(self, alpha=1.):
        """ELU with safe evaluation only on its negative branch."""
        d=self.data.copy(); neg=d<0
        p=d.copy(); p[neg]=alpha*np.expm1(d[neg]); deriv=np.ones_like(d); deriv[neg]=alpha*np.exp(d[neg])
        return self._result(p,(self,),'elu',lambda g:(g*deriv,))


def stable_sigmoid(x):
    """Compute sigmoid without overflow on either sign."""
    x=np.asarray(x); e=np.exp(-np.abs(x)); return np.where(x>=0,1/(1+e),e/(1+e))

"""Public entry point for the Tensor reverse-mode engine."""
from .tensor import Tensor, unbroadcast


def backward(output, grad=None):
    """Run reverse-mode autodiff from a Tensor output."""
    output.backward(grad)

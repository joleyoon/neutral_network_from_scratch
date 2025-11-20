import numpy as np

class Tensor:
    def __init__(self, data, requires_grad: bool = False):
        if not isinstance(data, np.ndarray):
            data = np.array(data, dtype=np.float32)
        self.data = data
        self.grad = None
        self.requires_grad = requires_grad

        self._backward = lambda: None
        self._prev = set()

    def __repr__(self):
        grad_state = None if self.grad is None else "set"
        return f"Tensor(shape={self.data.shape}, grad={grad_state})"

    @staticmethod
    def _match_shape(grad, shape):
        if grad.shape == shape:
            return grad
        if grad.ndim > len(shape):
            axes = tuple(range(grad.ndim - len(shape)))
            grad = grad.sum(axis=axes)
        while grad.ndim < len(shape):
            grad = np.expand_dims(grad, axis=0)
        for axis, dim in enumerate(shape):
            if dim == 1 and grad.shape[axis] != 1:
                grad = grad.sum(axis=axis, keepdims=True)
        return grad

    def backward(self):
        if self.grad is None:
            self.grad = np.ones_like(self.data, dtype=np.float32)

        topo = []
        visited = set()

        def build_topo(t):
            if t not in visited:
                visited.add(t)
                for child in t._prev:
                    build_topo(child)
                topo.append(t)

        build_topo(self)

        for t in reversed(topo):
            t._backward()

    def __add__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data + other.data,
                     requires_grad=self.requires_grad or other.requires_grad)

        def _backward():
            if self.requires_grad:
                grad = Tensor._match_shape(out.grad, self.data.shape)
                self.grad = (self.grad if self.grad is not None else 0) + grad
            if other.requires_grad:
                grad = Tensor._match_shape(out.grad, other.data.shape)
                other.grad = (other.grad if other.grad is not None else 0) + grad
        out._backward = _backward
        out._prev = {self, other}
        return out

    def __radd__(self, other):
        return self + other

    def __sub__(self, other):
        return self + (-1 * other)

    def __rsub__(self, other):
        return other + (-1 * self)

    def __mul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data * other.data,
                     requires_grad=self.requires_grad or other.requires_grad)

        def _backward():
            if self.requires_grad:
                grad = other.data * out.grad
                grad = Tensor._match_shape(grad, self.data.shape)
                self.grad = (self.grad if self.grad is not None else 0) + grad
            if other.requires_grad:
                grad = self.data * out.grad
                grad = Tensor._match_shape(grad, other.data.shape)
                other.grad = (other.grad if other.grad is not None else 0) + grad
        out._backward = _backward
        out._prev = {self, other}
        return out

    def __rmul__(self, other):
        return self * other

    def __matmul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data @ other.data,
                     requires_grad=self.requires_grad or other.requires_grad)

        def _backward():
            if self.requires_grad:
                self.grad = (self.grad if self.grad is not None else 0) + out.grad @ other.data.T
            if other.requires_grad:
                other.grad = (other.grad if other.grad is not None else 0) + self.data.T @ out.grad
        out._backward = _backward
        out._prev = {self, other}
        return out

    def relu(self):
        out = Tensor(np.maximum(0, self.data),
                     requires_grad=self.requires_grad)

        def _backward():
            if self.requires_grad:
                grad = out.grad * (self.data > 0)
                self.grad = (self.grad if self.grad is not None else 0) + grad
        out._backward = _backward
        out._prev = {self}
        return out

    def mean(self):
        out = Tensor(self.data.mean(), requires_grad=self.requires_grad)

        def _backward():
            if self.requires_grad:
                grad = out.grad * np.ones_like(self.data) / self.data.size
                self.grad = (self.grad if self.grad is not None else 0) + grad
        out._backward = _backward
        out._prev = {self}
        return out


if __name__ == "__main__":
    np.random.seed(0)
    x = Tensor(np.random.randn(4, 2).astype(np.float32), requires_grad=True)
    w = Tensor(np.random.randn(2, 3).astype(np.float32), requires_grad=True)
    b = Tensor(np.zeros((1, 3), dtype=np.float32), requires_grad=True)

    y = (x @ w + b).relu().mean()
    y.backward()

    print("Tensor test loss:", y.data)
    print("x.grad shape:", x.grad.shape)
    print("w.grad shape:", w.grad.shape)
    print("b.grad shape:", b.grad.shape)

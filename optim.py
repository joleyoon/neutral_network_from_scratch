import numpy as np
from tensor import Tensor

class SGD:
    def __init__(self, params, lr: float = 0.1):
        self.params = list(params)
        self.lr = lr

    def step(self):
        for p in self.params:
            if p.grad is not None:
                p.data -= self.lr * p.grad

    def zero_grad(self):
        for p in self.params:
            p.grad = None


if __name__ == "__main__":
    w = Tensor([[1.0, -1.0]], requires_grad=True)
    b = Tensor([[0.5, 0.5]], requires_grad=True)

    w.grad = np.ones_like(w.data)
    b.grad = np.ones_like(b.data) * 0.5

    opt = SGD([w, b], lr=0.1)
    opt.step()
    print("Updated w:", w.data)
    print("Updated b:", b.data)

    opt.zero_grad()
    print("Gradients after zero_grad:", w.grad, b.grad)

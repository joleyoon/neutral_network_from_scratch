import numpy as np
from tensor import Tensor


class Module:
    def parameters(self):
        return []

    def zero_grad(self):
        for p in self.parameters():
            p.grad = None


class Linear(Module):
    def __init__(self, in_features, out_features):
        self.W = Tensor(np.random.randn(in_features, out_features) * 0.01,
                        requires_grad=True)
        self.b = Tensor(np.zeros((1, out_features), dtype=np.float32),
                        requires_grad=True)

    def __call__(self, x: Tensor) -> Tensor:
        return (x @ self.W) + self.b

    def parameters(self):
        return [self.W, self.b]


class MLP(Module):
    def __init__(self, in_features, hidden_features, out_features):
        self.fc1 = Linear(in_features, hidden_features)
        self.fc2 = Linear(hidden_features, out_features)

    def __call__(self, x: Tensor) -> Tensor:
        x = self.fc1(x).relu()
        x = self.fc2(x)
        return x

    def parameters(self):
        return self.fc1.parameters() + self.fc2.parameters()


if __name__ == "__main__":
    np.random.seed(0)
    x = Tensor(np.random.randn(8, 1).astype(np.float32), requires_grad=True)

    linear = Linear(1, 2)
    out = linear(x)
    loss = out.mean()
    loss.backward()
    print("Linear test output shape:", out.data.shape)
    print("Linear weight grad shape:", linear.W.grad.shape)

    linear.zero_grad()
    mlp = MLP(1, 4, 1)
    pred = mlp(x)
    mlp_loss = (pred * pred).mean()
    mlp_loss.backward()
    print("MLP test loss:", mlp_loss.data)

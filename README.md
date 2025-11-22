# neural_network_from_scratch

This tiny project is a from-scratch recreation of the core math behind modern
neural networks so I can deepen my intuition. Everything is written in bare
NumPy, so every operation is explicit.

## Math overview

* **Tensor class** – stores data and builds a computation graph. Each operation
  (addition, matrix multiply, ReLU, mean) tracks parents and implements its own
  backward rule using the chain rule:  
  \[
  \frac{\partial L}{\partial x}
  =
  \frac{\partial L}{\partial y}
  \cdot
  \frac{\partial y}{\partial x}
  \]
  With topological backpropagation we accumulate gradients for shared nodes.

* **Linear layers** – implement the affine transform  
  \[
  y = xW + b
  \]
  where \(W\) and \(b\) are learnable parameters (`Tensor`s requiring grad).

* **MLP** – stacks two linear layers with a ReLU non-linearity to form a simple
  feed-forward network:  
  \[
  \hat{y} = (xW_1 + b_1) \text{ReLU} W_2 + b_2
  \]

* **Loss / training loop** – trains on synthetic linear data by minimizing mean
  squared error:  
  \[
  \text{MSE}(y, \hat{y}) = \frac{1}{N} \sum (y - \hat{y})^2
  \]
  Gradients flow from the loss back to every parameter.

* **SGD optimizer** – applies vanilla stochastic gradient descent (full-batch
  here):  
  \[
  \theta \leftarrow \theta - \eta \nabla_\theta L
  \]

Together these files show how the autograd engine, neural network layers, and
optimizer work together end to end. Running `python3 training_loop.py` trains
the MLP and prints loss values, making each step of neural network learning
transparent.

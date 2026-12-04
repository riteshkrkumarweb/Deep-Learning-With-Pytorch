# PyTorch `nn.Module` — Detailed Notes

**Source:** CampusX, PyTorch Playlist — Video 5: NN Module  
**Basis:** Notes and explanations below are based on the supplied video transcript. Small clarifications are included where they help explain the transcript accurately.

---

## 1. What you will learn

This lecture improves a manually written PyTorch neural-network training pipeline by using two built-in PyTorch modules:

- `torch.nn` — for neural-network layers, activation functions, loss functions, and utilities.
- `torch.optim` — for optimizers that update model parameters.

The lecture makes four main changes:

1. Build the neural network with `nn.Module` and built-in layers.
2. Use a built-in activation function such as `nn.Sigmoid`.
3. Use a built-in loss function such as `nn.BCELoss`.
4. Use a built-in optimizer such as `torch.optim.SGD`.

The result is a more organized, reusable, and maintainable training pipeline.

---

## 2. Quick revision: what came before this lecture?

The transcript reviews four earlier topics:

| Topic | Main idea |
|---|---|
| PyTorch introduction | What PyTorch is and its basic workflow |
| Tensors | PyTorch's data structure for storing and computing with numerical data |
| Autograd | Automatically calculates gradients |
| Training pipeline | The steps used to train a neural network |

The previous training pipeline involved manually creating weights and biases, calculating predictions and loss, calculating gradients, and updating parameters.

This lecture replaces several of those manual tasks with PyTorch's built-in functionality.

---

## 3. What is `torch.nn`?

### Meaning

`torch.nn` is PyTorch's neural-network module. It provides ready-made building blocks for constructing neural networks.

Instead of manually creating every weight, bias, layer, activation, and loss calculation, you can use existing PyTorch classes and functions.

### Main components

| Component | Examples | Purpose |
|---|---|---|
| Layers | `nn.Linear`, `nn.Conv2d`, `nn.LSTM` | Transform input data |
| Activation functions | `nn.ReLU`, `nn.Sigmoid`, `nn.Tanh` | Add non-linearity |
| Loss functions | `nn.BCELoss`, `nn.MSELoss`, cross-entropy loss | Measure prediction error |
| Containers | `nn.Sequential`, `nn.ModuleList` | Organize multiple modules |
| Utilities | `nn.Dropout` and other regularization tools | Support model design and training |

### Real-world analogy

Imagine building a house:

- A layer is like a wall or room component.
- An activation function is like a rule that changes how information moves through the network.
- A loss function is like an inspector measuring how far the finished work is from the target.
- An optimizer is like the worker who makes adjustments based on the inspector's feedback.

`torch.nn` provides many of the ready-made components. You still decide how to connect them.

### Why it matters

For a large network, manually creating and managing every parameter becomes difficult. Built-in modules make the model easier to build, inspect, train, and reuse.

---

## 4. Build a model by inheriting from `nn.Module`

The transcript's first model has:

- 5 input features
- 1 output neuron
- 5 weights and 1 bias
- A sigmoid activation function
- A binary-classification output

### Code

```python
import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, num_features):
        super().__init__()

        self.linear = nn.Linear(num_features, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.linear(x)
        out = self.sigmoid(out)
        return out
```

### Understand each part

#### `class Model(nn.Module):`

This creates a custom model class that inherits from PyTorch's `nn.Module`.

**Meaning:** The custom model gets the standard functionality PyTorch provides for neural-network modules.

That functionality includes tracking parameters and allowing the model to work with PyTorch's model and training utilities.

#### `def __init__(self, num_features):`

The constructor runs when you create an instance of the model.

`num_features` tells the model how many values each input example contains.

For example, if each customer record contains age, income, account age, number of purchases, and website visits, then there are 5 input features.

#### `super().__init__()`

This initializes the parent `nn.Module` class.

**Why it matters:** PyTorch needs the parent module initialization so that submodules and parameters assigned to the model are registered correctly.

#### `self.linear = nn.Linear(num_features, 1)`

`nn.Linear(in_features, out_features)` creates a fully connected linear layer.

Here:

- `in_features = num_features = 5`
- `out_features = 1`

The layer calculates:

\[
z = xW^T + b
\]

For one example with five input values, it learns five weights and one bias.

The layer automatically creates and registers these trainable parameters. You do not have to create the weight and bias tensors manually.

#### `self.sigmoid = nn.Sigmoid()`

This creates a sigmoid activation module.

The sigmoid function is:

\[
\sigma(z) = \frac{1}{1 + e^{-z}}
\]

It maps a real-valued input to a value between 0 and 1.

For binary classification, that value is often interpreted as the model's estimated probability for the positive class.

#### `def forward(self, x):`

The `forward` method describes how input data moves through the model.

In this model:

1. Input enters the linear layer.
2. The linear layer calculates a score.
3. Sigmoid converts that score to a value between 0 and 1.
4. The model returns the result.

---

## 5. Create input data and run a forward pass

```python
features = torch.rand(10, 5)

model = Model(features.shape[1])

output = model(features)
```

### Understand the shapes

`torch.rand(10, 5)` creates a tensor with shape `(10, 5)`:

- `10` = number of examples (rows)
- `5` = number of features per example (columns)

`features.shape[1]` is `5`, so the model is created with five input features.

The model's output shape is `(10, 1)`:

- One output for each of the 10 examples.
- One output value per example.

### Why write `model(features)` instead of `model.forward(features)`?

The transcript recommends calling the model directly:

```python
output = model(features)
```

PyTorch's module call machinery handles the call and invokes `forward` appropriately. Calling the model directly also allows PyTorch's registered hooks and other module-call behavior to work.

Use `model(input_tensor)` in normal code rather than calling `model.forward(input_tensor)` directly.

---

## 6. View the model summary with `torchinfo`

The transcript demonstrates:

```python
from torchinfo import summary

summary(model, input_size=(10, 5))
```

`torchinfo` is an additional package used to inspect a model's layers, output shapes, and parameter counts.

For the single-layer model:

- 5 weights
- 1 bias
- 6 trainable parameters in total

The parameter count is:

\[
(5 \times 1) + 1 = 6
\]

If `torchinfo` is not installed in your environment, install it before importing it:

```bash
pip install torchinfo
```

---

## 7. Build a model with a hidden layer

The next model in the transcript has this architecture:

- Input: 5 features
- Hidden layer: 3 neurons, followed by ReLU
- Output layer: 1 neuron, followed by sigmoid

### Architecture

```text
5 input features
       |
       v
Linear layer: 5 -> 3
       |
       v
ReLU activation
       |
       v
Linear layer: 3 -> 1
       |
       v
Sigmoid activation
       |
       v
1 output value
```

### Code

```python
class DeepModel(nn.Module):
    def __init__(self, num_features):
        super().__init__()

        self.linear1 = nn.Linear(num_features, 3)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(3, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.linear1(x)
        out = self.relu(out)
        out = self.linear2(out)
        out = self.sigmoid(out)
        return out
```

### What happens in each layer?

1. `nn.Linear(num_features, 3)` receives five values and produces three values.
2. `nn.ReLU()` applies ReLU to those three values.
3. `nn.Linear(3, 1)` receives the three values and produces one value.
4. `nn.Sigmoid()` maps the final value to the range 0–1.

ReLU is defined as:

\[
\operatorname{ReLU}(x) = \max(0, x)
\]

It replaces negative values with zero and leaves positive values unchanged.

### Calculate the number of parameters

**First layer: `nn.Linear(5, 3)`**

- Weights: \(5 \times 3 = 15\)
- Biases: \(3\)
- Total: \(18\)

**Second layer: `nn.Linear(3, 1)`**

- Weights: \(3 \times 1 = 3\)
- Biases: \(1\)
- Total: \(4\)

**Whole model:**

- Total weights: \(15 + 3 = 18\)
- Total biases: \(3 + 1 = 4\)
- Total trainable parameters: \(18 + 4 = 22\)

The activation functions add no trainable parameters in this model.

---

## 8. Use `nn.Sequential`

When layers are arranged in a simple sequence, PyTorch provides `nn.Sequential` to connect them in order.

### Code

```python
class SequentialModel(nn.Module):
    def __init__(self, num_features):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(num_features, 3),
            nn.ReLU(),
            nn.Linear(3, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.network(x)
```

### Meaning

`nn.Sequential` passes the output of each module to the next module in the order in which they are listed.

It performs the same sequence of operations as the `DeepModel` class above.

### Why use it?

It reduces repetitive code when the architecture is a straightforward chain of layers.

### When might it not be enough?

If a model needs branching paths, multiple inputs, skip connections, or complicated control flow, you may prefer to write the operations explicitly in `forward`.

---

## 9. Improve the training pipeline

The transcript now replaces manual parts of the original training pipeline with PyTorch's built-in modules.

### Improvement 1: use `nn.Module` for the model

```python
class TrainingModel(nn.Module):
    def __init__(self, num_features):
        super().__init__()

        self.linear = nn.Linear(num_features, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.linear(x)
        out = self.sigmoid(out)
        return out
```

The model's weights and bias are created and registered by `nn.Linear`.

### Improvement 2: use a built-in loss function

```python
loss_fn = nn.BCELoss()
```

`BCELoss` means Binary Cross Entropy Loss.

It measures the difference between predicted probabilities and binary target labels.

For this setup, the model applies sigmoid first, so `BCELoss` receives probabilities between 0 and 1.

**Shape reminder:** The prediction and target tensors should have compatible shapes. The transcript uses:

```python
loss = loss_fn(y_pred, y_train.view(-1, 1))
```

If `y_pred` has shape `(number_of_examples, 1)`, this reshapes a one-dimensional target tensor into the same two-dimensional shape.

The target values for binary classification are normally represented as floating-point values such as `0.0` and `1.0`.

### Improvement 3: use a built-in optimizer

```python
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=learning_rate
)
```

`SGD` means Stochastic Gradient Descent.

- `model.parameters()` gives the optimizer the model's trainable parameters.
- `lr` is the learning rate, which controls the size of parameter updates.

The optimizer uses the gradients calculated by backpropagation to update the parameters.

### Improvement 4: simplify the training loop

```python
for epoch in range(epochs):
    # Forward pass
    y_pred = model(X_train)

    # Calculate loss
    loss = loss_fn(y_pred, y_train.view(-1, 1))

    # Clear old gradients
    optimizer.zero_grad()

    # Calculate new gradients
    loss.backward()

    # Update model parameters
    optimizer.step()
```

### Understand the three optimizer/backpropagation calls

#### `optimizer.zero_grad()`

Clears gradients stored from the previous iteration.

PyTorch accumulates gradients by default. If you do not clear them, gradients from multiple iterations can add together unintentionally.

#### `loss.backward()`

Calculates gradients of the loss with respect to the model's trainable parameters using autograd.

In simple terms, it calculates how each parameter contributed to the current error.

#### `optimizer.step()`

Uses the calculated gradients to update the model parameters.

For basic gradient descent, the update idea is:

\[
\theta_{\text{new}} =
\theta_{\text{old}} -
\text{learning rate} \times \text{gradient}
\]

Here, \(\theta\) represents a trainable parameter such as a weight or bias.

### Why is the order important?

A typical iteration follows this order:

1. Make predictions.
2. Calculate the loss.
3. Clear old gradients.
4. Calculate gradients for the current loss.
5. Update parameters using those gradients.

The model then repeats this process for the next epoch.

---

## 10. Complete training example

This combines the lecture's model, loss function, optimizer, and training-loop ideas.

```python
import torch
import torch.nn as nn


class TrainingModel(nn.Module):
    def __init__(self, num_features):
        super().__init__()

        self.linear = nn.Linear(num_features, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.linear(x)
        out = self.sigmoid(out)
        return out


# Example data: 100 rows and 5 features
X_train = torch.rand(100, 5)

# Binary labels: 100 examples, one label per example
y_train = torch.randint(0, 2, (100, 1)).float()

# Create model
model = TrainingModel(num_features=X_train.shape[1])

# Define loss function and optimizer
loss_fn = nn.BCELoss()
learning_rate = 0.01
optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)

# Train
epochs = 10

for epoch in range(epochs):
    # 1. Forward pass
    y_pred = model(X_train)

    # 2. Calculate loss
    loss = loss_fn(y_pred, y_train)

    # 3. Clear gradients from the previous iteration
    optimizer.zero_grad()

    # 4. Backpropagation
    loss.backward()

    # 5. Update weights and biases
    optimizer.step()

    print(f"Epoch: {epoch + 1}, Loss: {loss.item():.4f}")
```

**Important:** This is a small demonstration using randomly generated data and labels. It demonstrates the mechanics of training; it does not represent a meaningful predictive task.

---

## 11. The complete training process: mental model

```text
Training data (X_train)
        |
        v
      Model
        |
        v
   Predictions
        |
        v
   Loss function <----- Actual labels (y_train)
        |
        v
     Loss value
        |
        v
 optimizer.zero_grad()
        |
        v
    loss.backward()
        |
        v
   optimizer.step()
        |
        v
 Updated weights and biases
        |
        v
    Next epoch
```

The model learns by repeatedly making predictions, measuring its error, calculating gradients, and updating its parameters.

---

## 12. Important distinctions

| Term | What it does | Example |
|---|---|---|
| `nn.Module` | Base class for custom neural-network modules | `class Model(nn.Module)` |
| `nn.Linear` | Performs a learned linear transformation | `nn.Linear(5, 1)` |
| `nn.Sigmoid` | Maps values to the range 0–1 | Output activation for this binary-classification example |
| `nn.ReLU` | Replaces negative values with zero | Hidden-layer activation |
| `nn.BCELoss` | Measures binary cross-entropy between probabilities and targets | `loss_fn(y_pred, y_train)` |
| `torch.optim.SGD` | Updates parameters using gradients | `optimizer.step()` |
| `nn.Sequential` | Chains modules in order | Linear → ReLU → Linear → Sigmoid |
| `forward()` | Defines the computation performed by the model | Input → layers → output |
| `backward()` | Calculates gradients | `loss.backward()` |
| `zero_grad()` | Clears stored gradients | `optimizer.zero_grad()` |

---

## 13. Common beginner mistakes to avoid

### Mistake 1: forgetting `super().__init__()`

Correct:

```python
class Model(nn.Module):
    def __init__(self):
        super().__init__()
```

It initializes the base module functionality.

### Mistake 2: calling `forward()` directly

Preferred:

```python
y_pred = model(X_train)
```

Rather than:

```python
y_pred = model.forward(X_train)
```

Calling the model directly uses PyTorch's module-call machinery.

### Mistake 3: mismatched prediction and target shapes

For example:

- Prediction: `(100, 1)`
- Target: `(100,)`

These shapes are different. Make them compatible, for example by reshaping the target:

```python
y_train = y_train.view(-1, 1)
```

### Mistake 4: forgetting to clear gradients

Include:

```python
optimizer.zero_grad()
```

before calculating the current iteration's gradients.

### Mistake 5: forgetting the optimizer update

`loss.backward()` calculates gradients; it does not itself update the weights.

You also need:

```python
optimizer.step()
```

### Mistake 6: confusing the optimizer and loss function

- The loss function measures the prediction error.
- Backpropagation calculates gradients from that error.
- The optimizer uses those gradients to update parameters.

They have different jobs.

---

## 14. Quick revision sheet

- `torch.nn` provides building blocks for neural networks.
- Custom PyTorch models commonly inherit from `nn.Module`.
- `super().__init__()` initializes the parent module.
- `nn.Linear(in_features, out_features)` creates a fully connected layer.
- `nn.Sigmoid()` maps values into the range 0–1.
- `nn.ReLU()` replaces negative values with zero.
- `forward()` defines the model's forward computation.
- Call `model(x)`, not `model.forward(x)`, in normal use.
- `nn.Sequential` chains modules in order.
- `nn.BCELoss()` calculates binary cross-entropy loss from probabilities and targets.
- `torch.optim.SGD()` creates an SGD optimizer.
- `optimizer.zero_grad()` clears stored gradients.
- `loss.backward()` calculates gradients.
- `optimizer.step()` updates parameters.
- For the 5 → 3 → 1 architecture, there are 22 trainable parameters: 18 weights and 4 biases.

---

## 15. Check your understanding

Try answering these without looking at the notes.

1. Why does a custom model inherit from `nn.Module`?
2. What does `super().__init__()` do?
3. What does `nn.Linear(5, 3)` mean?
4. How many weights and biases are in `nn.Linear(5, 3)`?
5. Why is sigmoid used in the lecture's binary-classification example?
6. What is the purpose of `nn.Sequential`?
7. What does `nn.BCELoss()` measure?
8. Why does the optimizer need `model.parameters()`?
9. What problem does `optimizer.zero_grad()` prevent?
10. What is the difference between `loss.backward()` and `optimizer.step()`?

### Answers

1. It makes the custom model a PyTorch module and enables its module functionality.
2. It initializes the parent `nn.Module`.
3. It maps 5 input features to 3 output values (neurons).
4. 15 weights and 3 biases, giving 18 parameters.
5. It maps the final score to a value between 0 and 1, suitable for a probability-style binary-classification output.
6. It connects modules in a simple sequence.
7. It measures binary cross-entropy between predicted probabilities and target labels.
8. The optimizer needs to know which parameters it should update.
9. It prevents gradients from unintentionally accumulating across training iterations.
10. `backward()` calculates gradients; `step()` uses them to update parameters.

---

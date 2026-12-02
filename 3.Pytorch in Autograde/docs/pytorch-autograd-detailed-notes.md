# PyTorch Autograd --- Detailed Notes

**Source:** CampusX, *PyTorch Autograd \| Video 3*\
**Based on:** The uploaded video transcript

------------------------------------------------------------------------

## 1. What is Autograd?

**Autograd** is PyTorch's automatic differentiation engine. It
automatically calculates derivatives (gradients) of tensor operations.

Gradients are essential when training machine learning and deep learning
models because optimizers use them to update model parameters, such as
weights and biases.

### Why do we need Autograd?

Consider a simple function:
$$
 y = x^2 
$$
Its derivative is:
$$
 \frac{dy}{dx} = 2x 
$$
For a more complex function:
$$
 y = x^2,\qquad z = \sin(y) 
$$
To calculate the derivative of $z$ with respect to $x$, we use the chain
rule:
$$
 \frac{dz}{dx} =
\frac{dz}{dy}\times\frac{dy}{dx} 
$$
As functions become nested, manually deriving and coding every
derivative becomes difficult. Neural networks are made up of many
connected operations, so manually calculating all their gradients would
be impractical.

**Autograd solves this problem by tracking operations and calculating
gradients automatically.**

------------------------------------------------------------------------

## 2. Neural Networks Are Nested Functions

A neural network performs a sequence of operations.

For a simple neuron:

1.  Use weights and bias to calculate $z$.
2.  Use $z$ to calculate the prediction.
3.  Compare the prediction with the actual target to calculate the loss.

For example:
$$
 z = wx+b 
$$
$$
 \hat{y} = \sigma(z) 
$$
$$
 L = \text{Loss}(\hat{y},y) 
$$
Here, the loss $L$ depends indirectly on the weight $w$ and bias $b$.

During backpropagation, we need:
$$
 \frac{dL}{dw} \qquad\text{and}\qquad
\frac{dL}{db} 
$$
Using the chain rule:
$$
 \frac{dL}{dw} = \frac{dL}{d\hat{y}} \times
\frac{d\hat{y}}{dz} \times \frac{dz}{dw} 
$$
$$
 \frac{dL}{db} = \frac{dL}{d\hat{y}} \times
\frac{d\hat{y}}{dz} \times \frac{dz}{db} 
$$
A large neural network contains many such operations. Autograd handles
this gradient calculation for us.

------------------------------------------------------------------------

## 3. Computation Graph

When gradient tracking is enabled, PyTorch records the tensor operations
that contribute to a result. These operations form a **computation
graph**.

The transcript describes this graph as a Directed Acyclic Graph (DAG).

Example:

``` python
import torch

x = torch.tensor(3.0, requires_grad=True)
y = x ** 2
```

-   `x` is the input tensor.
-   `requires_grad=True` tells PyTorch to track operations involving `x`
    so gradients can be calculated.
-   `y` is calculated from `x`.
-   PyTorch tracks the relationship between these operations.

When we call `y.backward()`, PyTorch traverses the graph in the backward
direction and calculates the gradient.

------------------------------------------------------------------------

## 4. Example 1 --- Derivative of a Scalar Function

### Problem

Given:
$$
 y=x^2 
$$
Find:
$$
 \frac{dy}{dx}\quad\text{at }x=3 
$$
### Mathematical solution
$$
 \frac{dy}{dx}=2x 
$$
At $x=3$:
$$
 \frac{dy}{dx}=2(3)=6 
$$
### PyTorch solution

``` python
import torch

# Create a tensor and enable gradient tracking
x = torch.tensor(3.0, requires_grad=True)

# Forward operation
y = x ** 2

# Calculate gradients
y.backward()

# Read the gradient
print(x.grad)  # tensor(6.)
```

### Understand the important lines

  -----------------------------------------------------------------------
  Code                                Meaning
  ----------------------------------- -----------------------------------
  `requires_grad=True`                Track operations involving this
                                      tensor for gradient calculation

  `y = x ** 2`                        Perform the forward calculation

  `y.backward()`                      Calculate gradients by
                                      backpropagating from `y`

  `x.grad`                            Access the gradient calculated for
                                      `x`
  -----------------------------------------------------------------------

**Result:** `x.grad` is 6, which matches the mathematical derivative.

------------------------------------------------------------------------

## 5. Example 2 --- Nested Functions and the Chain Rule

### Problem

Given:
$$
 y=x^2 
$$
$$
 z=\sin(y) 
$$
Find:
$$
 \frac{dz}{dx} 
$$
### Mathematical solution

Using the chain rule:
$$
 \frac{dz}{dx} =
\frac{dz}{dy}\times\frac{dy}{dx} 
$$
Since:
$$
 \frac{dz}{dy}=\cos(y) 
$$
and:
$$
 \frac{dy}{dx}=2x 
$$
Therefore:
$$
 \frac{dz}{dx}=2x\cos(x^2) 
$$
### PyTorch solution

``` python
import torch

x = torch.tensor(3.0, requires_grad=True)

y = x ** 2
z = torch.sin(y)

z.backward()

print(x.grad)
```

PyTorch automatically applies the chain rule through the recorded
operations.

**Important note about the transcript:** It reports an output of
approximately `-7.66`. That reported number does not match the
derivative of the displayed function at `x = 3`. The derivative is
(6\cos(9)), approximately `-5.466`. Run the code to verify the
actual result.

### Why might `y.grad` be empty?

The transcript explains that PyTorch stores gradients by default for
**leaf tensors** that require gradients. `y` is an intermediate tensor
in this example, so its gradient is not retained by default.

The input `x` is a leaf tensor, so its gradient is available through
`x.grad`.

------------------------------------------------------------------------

## 6. Example 3 --- Training a Single Neuron

The transcript demonstrates a single neuron (perceptron) using:

-   Input (x=6.7) (CGPA)
-   Target (y=0.0) (placement label)
-   Initial weight (w=1.0)
-   Initial bias (b=0.0)

The neuron calculates:
$$
 z=wx+b 
$$
$$
 \hat{y}=\sigma(z) 
$$
Then a binary cross-entropy loss is calculated from the prediction and
target.

### Manual gradient calculation

For the sigmoid output and binary cross-entropy setup shown in the
transcript, the gradients simplify to:
$$
 \frac{dL}{dw}=(\hat{y}-y)x 
$$
$$
 \frac{dL}{db}=(\hat{y}-y) 
$$
The transcript first describes the individual chain-rule terms and then
combines them into these expressions.

### Using Autograd

``` python
import torch

# Input and target
x = torch.tensor(6.7)
y = torch.tensor(0.0)

# Parameters that need gradients
w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)

# Forward pass
z = w * x + b
y_pred = torch.sigmoid(z)

# Calculate loss
loss_fn = torch.nn.BCELoss()
loss = loss_fn(y_pred, y)

# Backward pass
loss.backward()

# Read gradients
print(w.grad)
print(b.grad)
```

The key point is that one call:

``` python
loss.backward()
```

calculates gradients for both `w` and `b`, because both parameters
contributed to the loss and have gradient tracking enabled.

The transcript reports gradients of approximately `6.6999` for both
parameters.

------------------------------------------------------------------------

## 7. Autograd with Vector Inputs

Autograd also works with vectors and tensors, not only scalar inputs.

### Example

``` python
import torch

x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)

y = (x ** 2).mean()

y.backward()

print(x.grad)
```

### Understand the calculation

The output is:
$$
 y=\frac{x_1^2+x_2^2+x_3^2}{3} 
$$
The partial derivatives are:
$$
 \frac{\partial y}{\partial x_1}=\frac{2x_1}{3} 
$$
$$
 \frac{\partial y}{\partial x_2}=\frac{2x_2}{3} 
$$
$$
 \frac{\partial y}{\partial x_3}=\frac{2x_3}{3} 
$$
For the input vector `[1.0, 2.0, 3.0]`, the gradient is:

``` text
tensor([0.6667, 1.3333, 2.0000])
```

**Key idea:** Each input element receives its own partial derivative.

------------------------------------------------------------------------

## 8. Clearing Gradients

PyTorch accumulates gradients when `.backward()` is called repeatedly.
It adds new gradients to the existing values instead of replacing them.

That is why gradients normally need to be cleared between training
iterations.

The transcript shows:

``` python
x.grad.zero_()
```

This sets the existing gradient values to zero in place.

### Small demonstration

``` python
import torch

x = torch.tensor(2.0, requires_grad=True)

y = x ** 2
y.backward()
print(x.grad)  # 4

y = x ** 2
y.backward()
print(x.grad)  # 8: gradients accumulated

x.grad.zero_()

y = x ** 2
y.backward()
print(x.grad)  # 4: starts accumulating from zero
```

In model training, optimizers commonly provide a convenient way to clear
parameter gradients, such as `optimizer.zero_grad()`.

------------------------------------------------------------------------

## 9. Disabling Gradient Tracking

During inference (making predictions with a trained model), we generally
do not need to calculate gradients.

Disabling gradient tracking can reduce unnecessary computation and
memory usage.

The transcript presents three approaches.

### Method 1 --- Change `requires_grad`

``` python
x.requires_grad_(False)
```

This disables gradient tracking for the tensor.

### Method 2 --- Detach a tensor

``` python
z = x.detach()
```

`detach()` creates a tensor separated from the current computation
graph. The detached tensor does not track the previous operations for
gradient calculation.

### Method 3 --- Use `torch.no_grad()`

``` python
with torch.no_grad():
    y = x ** 2
```

Operations inside this context are not recorded for gradient
calculation.

The transcript identifies `torch.no_grad()` as the most convenient of
these three approaches for inference.

------------------------------------------------------------------------

## 10. Important Terms to Remember

  -----------------------------------------------------------------------
  Term                                Meaning
  ----------------------------------- -----------------------------------
  Autograd                            PyTorch's automatic differentiation
                                      engine

  Derivative                          Measures how a function's output
                                      changes with respect to an input

  Gradient                            Derivative information used to
                                      update model parameters

  Chain rule                          Rule for differentiating nested
                                      functions

  Computation graph                   Recorded relationships between
                                      tensor operations

  DAG                                 Directed Acyclic Graph

  `requires_grad=True`                Enables gradient tracking for a
                                      tensor

  `backward()`                        Computes gradients by
                                      backpropagation

  `.grad`                             Stores the gradient for a tensor
                                      when retained

  Leaf tensor                         A tensor at the beginning of the
                                      tracked computation graph

  Intermediate tensor                 A tensor produced by an operation
                                      within the graph

  Gradient accumulation               Adding new gradients to previously
                                      stored gradients

  `zero_()`                           In-place operation that sets values
                                      to zero

  `detach()`                          Separates a tensor from its
                                      previous computation graph

  `torch.no_grad()`                   Context manager that disables
                                      gradient recording
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## 11. Complete Learning Flow

``` text
Create input and parameters
          |
          v
Enable gradient tracking
(requires_grad=True)
          |
          v
Forward pass
Perform tensor operations
          |
          v
Calculate prediction
          |
          v
Calculate loss
          |
          v
Backward pass
loss.backward()
          |
          v
Read gradients
parameter.grad
          |
          v
Update parameters using an optimizer
          |
          v
Clear gradients
optimizer.zero_grad()
          |
          v
Repeat for the next training iteration
```

The transcript focuses on gradient calculation. The parameter-update
step is included here to show where the calculated gradients fit into
the wider training process.

------------------------------------------------------------------------

## 12. Quick Revision

1.  **What is Autograd?**\
    PyTorch's automatic differentiation engine for calculating
    gradients.

2.  **Why is Autograd needed?**\
    Neural networks contain many nested operations, making manual
    gradient calculations impractical.

3.  **What does `requires_grad=True` do?**\
    It tells PyTorch to track operations involving that tensor for
    gradient calculation.

4.  **What does `backward()` do?**\
    It calculates gradients by propagating derivatives backward through
    the computation graph.

5.  **Where can we access a parameter's gradient?**\
    Through its `.grad` attribute.

6.  **Why do we clear gradients?**\
    Because gradients accumulate across backward calls.

7.  **Why disable gradient tracking during inference?**\
    Because gradient calculations are unnecessary for ordinary
    predictions.

8.  **What is the chain rule's role?**\
    It connects derivatives through nested functions.

------------------------------------------------------------------------

## 13. Suggested Practice

Try these exercises without looking at the solutions first.

### Exercise 1 --- Basic derivative

Calculate the derivative of:
$$
 y=x^3 
$$
at (x=2), using PyTorch Autograd.

Expected mathematical result: `12`.

### Exercise 2 --- Nested functions

Given:
$$
 y=x^2,\qquad z=\cos(y) 
$$
Calculate (dz/dx) at (x=2) using PyTorch.

### Exercise 3 --- Vector gradients

Given:

``` python
x = torch.tensor([2.0, 4.0, 6.0], requires_grad=True)
y = (x ** 2).mean()
```

Call `backward()` and inspect `x.grad`.

### Exercise 4 --- Gradient accumulation

Call `.backward()` twice on the same computational expression
(rebuilding the expression after the first backward pass). Observe how
the gradient changes. Then clear it with `zero_()` and try again.

### Exercise 5 --- Single neuron

Create a neuron with a weight and bias, calculate its prediction and
loss, call `loss.backward()`, and inspect both gradients.

------------------------------------------------------------------------

## Final Takeaway

**Autograd automates the derivative calculations required by
backpropagation.**

You define the forward computations, tell PyTorch which tensors need
gradients, calculate the loss, and call `.backward()`. PyTorch uses the
computation graph and chain rule to calculate the gradients needed for
model training.

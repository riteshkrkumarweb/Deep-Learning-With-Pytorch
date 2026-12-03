# PyTorch Training Pipeline

## 1. What the lesson teaches

The lesson builds a simple neural network manually to demonstrate the
standard PyTorch training pipeline.

The model has:

-   30 input features
-   30 weights
-   1 bias
-   1 output neuron
-   A sigmoid activation function

The training pipeline consists of:

1.  Load and prepare the dataset.
2.  Create the neural-network model.
3.  Perform a forward pass.
4.  Calculate the loss.
5.  Perform backpropagation.
6.  Update the model parameters.
7.  Reset the gradients.
8.  Evaluate the model on test data.

The video intentionally implements the model, loss function, and
gradient-descent updates manually. Later lessons are expected to
introduce PyTorch's built-in neural-network modules, loss functions, and
optimizers.

## 2. Dataset: Breast Cancer classification

The example uses a breast-cancer dataset for a **binary classification**
problem.

The transcript describes the dataset as having:

-   569 rows
-   33 columns initially
-   Two columns removed: `id` and `Unnamed: 32`
-   30 remaining input features

The target represents one of two classes. The transcript encodes those
classes as `0` and `1`.

## 3. Data preprocessing

### 3.1 Remove unnecessary columns

The `id` and `Unnamed: 32` columns are removed because they are not used
as model input in this example.

### 3.2 Split the dataset

The data is separated into training and test sets:

  Variable    Purpose
  ----------- -------------------------------------------
  `X_train`   Input features used to train the model
  `X_test`    Input features used to evaluate the model
  `y_train`   Correct labels for training examples
  `y_test`    Correct labels for test examples

### 3.3 Scale the input features

The transcript uses `StandardScaler` because the input features have
different numerical scales.

Standardization:

$$
z = \\frac{x - \\mu}{\\sigma}
$$

Where:

-   $x$ = original feature value
-   $\\mu$ = mean
-   $\\sigma$ = standard deviation
-   $z$ = standardized value

The scaler should be fitted on the training data and then used to
transform both training and test data. This prevents information from
the test set from influencing the fitted preprocessing step.

### 3.4 Encode target labels

The transcript uses `LabelEncoder` to convert the two target classes
from letters into numerical labels:

-   `0`
-   `1`

This makes the target suitable for the binary-classification calculation
demonstrated in the video.

### 3.5 Convert NumPy arrays into PyTorch tensors

The transcript uses `torch.from_numpy()` to convert the prepared NumPy
arrays into PyTorch tensors.

``` python
X_train_tensor = torch.from_numpy(X_train)
X_test_tensor = torch.from_numpy(X_test)

y_train_tensor = torch.from_numpy(y_train)
y_test_tensor = torch.from_numpy(y_test)
```

The transcript notes that the feature tensors are `float64`. The model
parameters are also created with `torch.float64` so the data types
match.

> **Important:** PyTorch operations such as matrix multiplication
> require compatible tensor data types. A `float64` input and `float32`
> weight can cause a dtype mismatch.

## 4. Model architecture

The video creates a Python class named `MySimpleNeuralNetwork`.

The model has one neuron. Since the input has 30 features, the neuron
has 30 weights and one bias.

The model first calculates:

$$
z = XW + b
$$

Then applies sigmoid:

$$
\\hat{y} = \\sigma(z) = \\frac{1}{1 + e^{-z}}
$$

The sigmoid output is between 0 and 1.

### Parameter shapes

For a batch of examples:

  Tensor               Shape
  -------------------- --------------------
  Input `X`            `(batch_size, 30)`
  Weights `W`          `(30, 1)`
  Bias `b`             One value
  Output `z`           `(batch_size, 1)`
  Prediction `y_hat`   `(batch_size, 1)`

The weights and bias are created with `requires_grad=True` so Autograd
can calculate their gradients.

## 5. The four main training operations

### 5.1 Forward pass

The input is passed through the model:

``` python
y_pred = model.forward(X_train_tensor)
```

The model performs:

$$
z = XW + b
$$

$$
\\hat{y} = \\sigma(z)
$$

It returns one prediction for each input example.

### 5.2 Loss calculation

The task is binary classification, so the transcript manually implements
Binary Cross-Entropy (BCE).

For one example:

$$
L = -\\left[y\\log(\\hat{y}) +
(1-y)\\log(1-\\hat{y})\\right]
$$

For $N$ examples, the average loss is:

$$
L_{mean} =
-\\frac{1}{N}\\sum_{i=1}^{N}
\\left[
y_i\\log(\\hat{y}_i) +
(1-y_i)\\log(1-\\hat{y}_i)
\\right]
$$

Where:

-   $y_i$ = actual label
-   $\\hat{y}_i$ = predicted probability
-   $N$ = number of examples

The loss function compares the predicted probabilities with the actual
labels and returns an overall loss.

### 5.3 Backward pass

The transcript calls:

``` python
loss.backward()
```

Autograd calculates how the loss changes with respect to the model's
parameters:

$$
\\frac{\\partial L}{\\partial W}
\\qquad
\\frac{\\partial L}{\\partial b}
$$

The gradients are stored in:

``` python
model.weights.grad
model.bias.grad
```

### 5.4 Parameter update

The transcript manually applies gradient descent:

$$
W_{new} = W_{old} -
\\eta\\frac{\\partial L}{\\partial W}
$$

$$
b_{new} = b_{old} -
\\eta\\frac{\\partial L}{\\partial b}
$$

Here, $\\eta$ is the learning rate.

The updates are made inside `torch.no_grad()`:

``` python
with torch.no_grad():
    model.weights -= learning_rate * model.weights.grad
    model.bias -= learning_rate * model.bias.grad
```

This prevents the parameter-update operations from being tracked as part
of another computation graph.

## 6. Reset gradients

PyTorch accumulates gradients by default. A new call to `backward()`
adds gradients to the existing `.grad` values.

The transcript resets them after each parameter update:

``` python
model.weights.grad.zero_()
model.bias.grad.zero_()
```

This ensures that the next training iteration starts with zeroed
gradients.

## 7. Training loop

The transcript uses 25 epochs. Each epoch repeats the training
operations.

``` python
for epoch in range(epochs):

    # 1. Forward pass
    y_pred = model.forward(X_train_tensor)

    # 2. Calculate loss
    loss = model.loss_function(y_pred, y_train_tensor)

    # 3. Backpropagation
    loss.backward()

    # 4. Update parameters
    with torch.no_grad():
        model.weights -= learning_rate * model.weights.grad
        model.bias -= learning_rate * model.bias.grad

    # 5. Reset gradients
    model.weights.grad.zero_()
    model.bias.grad.zero_()

    print(f"Epoch: {epoch + 1}, Loss: {loss.item()}")
```

This is a structural representation of the transcript's loop. The
transcript text does not provide the exact full loss-function code or a
numeric learning-rate value, so those details are not fabricated here.

## 8. Evaluation

After training, the transcript runs the model on the test inputs.

``` python
with torch.no_grad():
    y_pred = model.forward(X_test_tensor)
```

The predictions are probabilities between 0 and 1. To calculate
accuracy, the transcript converts them into class labels using a
threshold of `0.5`:

$$
\\hat{y}_{class} =
\\begin{cases}
1 & \\text{if } \\hat{y} > 0.5 \\\\
0 & \\text{otherwise}
\\end{cases}
$$

Accuracy:

$$
Accuracy =
\\frac{\\text{Number of correct predictions}}
{\\text{Total number of predictions}}
$$

The video reports approximately **51% accuracy** for its demonstration.
It emphasizes that model performance is not the goal of this lesson.

## 9. Manual implementation and the next PyTorch abstractions

  -----------------------------------------------------------------------
  Manually implemented in this lesson PyTorch feature previewed for later
  ----------------------------------- -----------------------------------
  Model class, weights and bias       `torch.nn` / `nn.Module`

  Binary Cross-Entropy calculation    Built-in loss functions

  Gradient-descent parameter updates  `torch.optim`

  Gradient calculation                Autograd (`loss.backward()`)
  -----------------------------------------------------------------------

## 10. Key takeaways

-   One neuron with 30 input features has 30 weights and one bias.
-   The forward pass calculates $XW+b$ and applies sigmoid.
-   Binary Cross-Entropy measures the prediction error.
-   `loss.backward()` calculates gradients through Autograd.
-   Gradient descent uses gradients to update parameters.
-   PyTorch accumulates gradients, so they must be reset.
-   `torch.no_grad()` is useful for parameter updates and evaluation.
-   Evaluation checks the model on test data without updating
    parameters.

------------------------------------------------------------------------

# Part B --- Concept-by-Concept Explanation (Beginner-Friendly)

This section explains what each step means, why it is needed, and how to
think about it with a practical example.

## 1. What is a training pipeline?

**Meaning**

A training pipeline is the sequence of operations used to teach a model
from data.

**Real example**

Imagine teaching a student to recognize whether an email is spam:

1.  Show the student an email.
2.  Ask for a prediction: spam or not spam.
3.  Compare the answer with the correct answer.
4.  Measure the mistake.
5.  Give feedback.
6.  Improve the student's next answer.

A neural network follows a similar process, except it learns by
adjusting numerical parameters called weights and biases.

**How it works**

The model receives data, makes a prediction, calculates loss, computes
gradients, and updates its parameters. This process repeats.

**Why it matters**

The same basic training structure is used for much larger neural
networks too. The model architecture may change, but the central
training process remains recognizable.

## 2. What is binary classification?

**Meaning**

Binary classification is a machine-learning task in which the model
chooses between two classes.

**Real example**

For the dataset in this lesson, the target represents one of two
breast-cancer classes.

Other examples include:

-   Spam / not spam
-   Fraud / not fraud
-   Cat / dog

**How it works**

The model produces a probability-like output between 0 and 1. A
threshold, such as `0.5`, can convert that output into one of the two
class labels.

**Why it matters**

The type of problem helps determine which output activation and loss
function are suitable. This lesson uses sigmoid and Binary
Cross-Entropy.

## 3. Why do we split data into training and test sets?

**Meaning**

Training data is used to learn model parameters. Test data is held back
to evaluate the trained model.

**Real example**

Suppose you practise with 100 questions and then take a separate
20-question exam. The practice questions help you learn; the exam checks
whether you can handle questions you have not practised on.

**How it works**

-   `X_train` and `y_train` are used during training.
-   `X_test` and `y_test` are kept for final evaluation.

**Why it matters**

Testing on the same examples used for training does not give a fair
estimate of how well the model handles unseen data.

## 4. Why do we scale features?

**Meaning**

Feature scaling puts numerical input features onto comparable scales.

**Real example**

Imagine a dataset containing:

-   Age: `35`
-   Salary: `50000`
-   Number of purchases: `4`

The numerical ranges are very different. A learning algorithm can be
affected by these scale differences.

**How it works**

StandardScaler transforms a value using:

$$
z = \\frac{x - \\mu}{\\sigma}
$$

For example, if a feature value is `60`, its training mean is `50`, and
its training standard deviation is `5`:

$$
z = \\frac{60-50}{5}=2
$$

The standardized value is `2`.

**Why it matters**

Scaling often makes optimization easier for neural networks. In this
lesson, the transcript uses StandardScaler before converting the arrays
into tensors.

## 5. Why convert NumPy arrays into tensors?

**Meaning**

A PyTorch tensor is a data structure that PyTorch uses for numerical
computation.

**Real example**

Think of NumPy arrays and PyTorch tensors as two compatible ways of
storing numerical data. Since the model is being built with PyTorch
operations, the data is converted into PyTorch's format.

**How it works**

``` python
X_train_tensor = torch.from_numpy(X_train)
```

This creates a tensor from the NumPy array.

**Why it matters**

PyTorch tensor operations work with Autograd and the rest of the PyTorch
model-building workflow.

### A note about data types

A tensor can contain values stored as `float32`, `float64`, integers,
and other data types.

For example:

``` python
x = torch.tensor([1.0, 2.0], dtype=torch.float64)
```

This creates a tensor with 64-bit floating-point values.

The input and model parameters should use compatible data types. If they
do not, operations such as matrix multiplication may raise a dtype
error.

## 6. What are weights and bias?

**Meaning**

Weights determine how strongly each input feature contributes to the
neuron's calculation. Bias is an additional learnable value added to
that calculation.

**Real example**

Imagine estimating a house price using:

-   House size
-   Number of bedrooms
-   Distance from the city

A simplified model might be:

$$
Price = (w_1 \\times Size)
+ (w_2 \\times Bedrooms)
+ (w_3 \\times Distance) + b
$$

Each weight controls the contribution of one feature. The bias shifts
the overall result.

**How it works**

The lesson has 30 input features, so it creates 30 weights. It has one
output neuron, so it creates one bias.

**Why it matters**

Weights and bias are the learnable parameters. Training changes them so
that the model's predictions become more useful.

## 7. What does `requires_grad=True` mean?

**Meaning**

It tells PyTorch to track operations involving a tensor so that
gradients can be calculated for it.

**Real example**

Suppose:

$$
y = x^2
$$

The derivative is:

$$
\\frac{dy}{dx}=2x
$$

If $x=3$, the derivative is $6$.

Autograd can calculate such derivatives automatically when the
operations are tracked.

**How it works**

``` python
w = torch.tensor([2.0], requires_grad=True)
```

When a loss is calculated using `w`, PyTorch tracks the relevant
operations. Calling `backward()` can then calculate the gradient for
`w`.

**Why it matters**

The model needs gradients to know how its weights and bias should change
during training.

## 8. What is the forward pass?

**Meaning**

The forward pass is the process of passing input data through the model
to produce predictions.

**Real example**

Imagine a student receives a question and writes an answer. Producing
the answer is like the forward pass.

**How it works**

The lesson's neuron calculates:

$$
z = XW+b
$$

Then applies sigmoid:

$$
\\hat{y}=\\frac{1}{1+e^{-z}}
$$

For a single example with three features, imagine:

-   Inputs: $[2, 3, 1]$
-   Weights: $[0.5, 0.2, -0.1]$
-   Bias: $0.4$

Then:

$$
z=(2\\times0.5)+(3\\times0.2)+(1\\times-0.1)+0.4
$$

$$
z=1.9
$$

The sigmoid output is approximately:

$$
\\hat{y}=\\sigma(1.9)\\approx0.87
$$

This is an illustrative calculation with three inputs, not the
30-feature dataset's actual prediction.

**Why it matters**

The forward pass generates the prediction that will be compared with the
correct target.

## 9. What is the sigmoid function?

**Meaning**

Sigmoid is an activation function that maps a real-valued input into a
value strictly between 0 and 1.

**Real example**

If a model produces a sigmoid output of `0.87`, it can be interpreted as
an estimated probability of the positive class, assuming the model and
training setup support that interpretation.

**How it works**

$$
\\sigma(z)=\\frac{1}{1+e^{-z}}
$$

Some example values:

    Input $z$   Approximate sigmoid output
  ----------- ----------------------------
           -2                         0.12
            0                         0.50
            2                         0.88

**Why it matters**

For this binary-classification example, sigmoid gives an output that can
be compared with binary labels using Binary Cross-Entropy.

## 10. What is a loss function?

**Meaning**

A loss function measures how wrong a model's predictions are compared
with the correct answers.

**Real example**

Suppose the correct label is `1`.

-   Prediction `0.95`: the model is confidently correct.
-   Prediction `0.10`: the model is confidently wrong.

A suitable loss function assigns a much larger penalty to the second
prediction.

**How it works**

The lesson uses Binary Cross-Entropy:

$$
L = -\\left[y\\log(\\hat{y})+
(1-y)\\log(1-\\hat{y})\\right]
$$

For `y = 1`, this simplifies to:

$$
L=-\\log(\\hat{y})
$$

So a prediction close to `1` has a small loss, while a prediction close
to `0` has a large loss.

For `y = 0`, it simplifies to:

$$
L=-\\log(1-\\hat{y})
$$

**Why it matters**

The loss gives training a numerical objective to minimize. The model
uses its gradients to adjust parameters in an attempt to reduce that
loss.

## 11. What is backpropagation?

**Meaning**

Backpropagation is the process of calculating how the loss changes with
respect to the model's parameters by applying the chain rule.

**Real example**

Suppose your final exam score depends on several smaller steps. If you
want to understand which step affected the final score, you trace the
effect backward through the calculations.

Backpropagation similarly traces how each parameter contributes to the
final loss.

**How it works**

The model calculates a loss, then:

``` python
loss.backward()
```

PyTorch's Autograd calculates derivatives such as:

$$
\\frac{\\partial L}{\\partial W}
$$

and:

$$
\\frac{\\partial L}{\\partial b}
$$

These gradients are stored in each parameter's `.grad` attribute.

**Why it matters**

The gradients tell the optimizer---or the manual gradient-descent code
in this lesson---how the parameters should be changed to reduce loss.

## 12. What is gradient descent?

**Meaning**

Gradient descent is an optimization algorithm that updates parameters in
the direction that reduces the loss.

**Real example**

Imagine standing on a hill in fog and trying to reach the lowest point.
You feel which direction slopes downward and take a step. You repeat
until you reach a lower area.

The gradient gives the slope; the learning rate controls the step size.

**How it works**

For a weight:

$$
W_{new}=W_{old}-\\eta\\frac{\\partial L}{\\partial W}
$$

For the bias:

$$
b_{new}=b_{old}-\\eta\\frac{\\partial L}{\\partial b}
$$

**Why subtract the gradient?**

The gradient points in the direction of the steepest increase.
Subtracting it moves in the opposite direction, which is the direction
of local decrease.

**Why it matters**

The model's weights and bias need to change during training. Gradient
descent uses the calculated gradients to make those changes.

## 13. What is the learning rate?

**Meaning**

The learning rate controls how large a parameter update is.

**Real example**

Imagine walking down a hill:

-   Very large steps may make you jump past the lowest point.
-   Very small steps may take a long time.
-   A suitable step size can help you make steady progress.

**How it works**

The learning rate is represented by $\\eta$:

$$
W_{new}=W_{old}-\\eta\\times Gradient
$$

**Why it matters**

If the learning rate is too high, training can become unstable. If it is
too low, training can progress very slowly.

The transcript explains that a learning rate is defined, but its spoken
text does not specify the exact numeric value.

## 14. Why use `torch.no_grad()` during parameter updates?

**Meaning**

`torch.no_grad()` temporarily disables gradient tracking for operations
inside its context.

**Real example**

During a parameter update, the model is changing a weight using a
gradient it has already calculated. It does not need to calculate
another gradient for the act of changing that weight.

**How it works**

``` python
with torch.no_grad():
    model.weights -= learning_rate * model.weights.grad
```

**Why it matters**

It prevents unnecessary computation-graph tracking during the parameter
update.

## 15. Why do gradients need to be zeroed?

**Meaning**

PyTorch accumulates gradients by default. Resetting gradients clears the
old values before the next backward pass.

**Real example**

Suppose today's expense calculation should start from zero. If
yesterday's total remains in the calculator, today's result will include
both days. That is not what you intended.

Gradient accumulation can cause the same kind of unwanted carry-over.

**How it works**

``` python
model.weights.grad.zero_()
model.bias.grad.zero_()
```

The next call to `loss.backward()` can then calculate fresh gradients
for the next iteration.

**Why it matters**

Without resetting gradients in this particular loop, gradients from
multiple epochs would be added together, changing the intended update.

## 16. What is an epoch?

**Meaning**

An epoch is one complete pass through the training dataset.

**Real example**

If you have 455 training examples and the model processes all 455
examples once, that is one epoch in this full-batch training example.

If you repeat the process 25 times, you have trained for 25 epochs.

**How it works**

``` python
for epoch in range(epochs):
    # training steps
```

**Why it matters**

Training is repeated because one pass through the data is often not
enough for the model to learn useful parameters.

> In this transcript's example, the full training set is used in each
> epoch. This is full-batch training, not mini-batch training.

## 17. What is model evaluation?

**Meaning**

Evaluation measures how well the trained model performs on data that was
held out from training.

**Real example**

The training set is like practice material. The test set is like a
separate exam.

**How it works**

The model predicts on `X_test_tensor`. The transcript uses
`torch.no_grad()` because it is not updating parameters during
evaluation.

The sigmoid probabilities are converted into labels using a threshold of
`0.5`, then compared with `y_test`.

**Why it matters**

Evaluation provides an indication of how well the model handles data it
did not train on.

## 18. What is accuracy?

**Meaning**

Accuracy is the fraction of predictions that are correct.

**Real example**

If a model predicts 80 examples correctly out of 100:

$$
Accuracy=\\frac{80}{100}=0.80=80\\%
$$

**How it works**

Compare predicted class labels with actual class labels, count matches,
and divide by the total number of examples.

**Why it matters**

Accuracy is easy to understand, but it is not always
sufficient---especially when one class is much more common than the
other. The video uses it as a simple evaluation metric, not as a
complete model-quality analysis.

------------------------------------------------------------------------

# Part C --- Put the Whole Pipeline Together

## 1. The complete mental model

Remember this sequence:

``` text
                 TRAINING
                    |
                    v
              Input features
                    |
                    v
               Forward pass
                    |
                    v
                Prediction
                    |
                    v
              Calculate loss
                    |
                    v
              Backpropagation
                    |
                    v
             Calculate gradients
                    |
                    v
             Update parameters
                    |
                    v
              Reset gradients
                    |
                    v
             Next epoch / repeat


                 EVALUATION
                    |
                    v
                Test inputs
                    |
                    v
               Forward pass
                    |
                    v
                Predictions
                    |
                    v
            Convert to class labels
                    |
                    v
             Compare with targets
                    |
                    v
                Accuracy
```

## 2. The most important distinction

  -----------------------------------------------------------------------
  Operation                           What it answers
  ----------------------------------- -----------------------------------
  Forward pass                        What does the model predict?

  Loss calculation                    How wrong is the prediction?

  Backpropagation                     How does each parameter affect the
                                      loss?

  Gradient descent                    How should the parameters change?

  Gradient reset                      How do we start the next iteration
                                      cleanly?

  Evaluation                          How well does the trained model
                                      perform on held-out data?
  -----------------------------------------------------------------------

## Final one-line summary

**A PyTorch training pipeline repeatedly makes predictions, measures
error, calculates gradients, updates weights and bias, and clears
gradients---then evaluates the trained model on separate test data.**

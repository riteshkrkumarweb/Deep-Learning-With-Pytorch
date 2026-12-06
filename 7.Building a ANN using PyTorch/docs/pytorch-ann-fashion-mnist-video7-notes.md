# Building an Artificial Neural Network (ANN) Using PyTorch
---------------------------------------------------------------------
## 1. Learning Objectives

After working through this lesson, you should be able to:

-   Prepare image data for a PyTorch classification task.
-   Split data into training and testing sets.
-   Scale pixel values.
-   Create a custom `Dataset` class.
-   Use `DataLoader` to create mini-batches.
-   Define a neural network using `nn.Module` and `nn.Sequential`.
-   Train a model using a loss function, backpropagation, and an
    optimizer.
-   Evaluate a model using test accuracy.
-   Explain why `model.eval()` and `torch.no_grad()` are used during
    evaluation.

------------------------------------------------------------------------

## 2. Recap: PyTorch Fundamentals

The video builds on six earlier topics in the CampusX PyTorch series:

1.  **Introduction to PyTorch** --- PyTorch fundamentals and background.
2.  **Tensors** --- Working with PyTorch tensors.
3.  **Autograd** --- Automatic gradient calculation.
4.  **Custom training pipeline** --- The basic structure of a training
    loop.
5.  **`nn.Module`** --- Neural-network layers and containers.
6.  **Dataset and DataLoader** --- Mini-batches and data-loading
    pipelines.

These concepts are combined in this lesson to build an ANN.

------------------------------------------------------------------------

## 3. Dataset: Fashion MNIST

The lesson uses Fashion MNIST rather than a more complicated real-world
dataset, so the focus can remain on learning PyTorch.

### Dataset characteristics

-   Approximately **70,000 images**.
-   Each image is **28 × 28 pixels**.
-   Images are grayscale.
-   There are **10 clothing-related classes**, such as shoes, jackets,
    and bags.
-   The task is **multi-class classification**.

Each image contains:

\[ 28 `\times 28`{=tex} = 784 `\text{ pixel values}`{=tex} \]

The ANN receives these 784 values as input after the image is flattened.

### Why use only 6,000 images in this video?

The video uses CPU training because GPU acceleration has not yet been
introduced in the series. To keep training time manageable, it selects a
subset:

  Split         Number of images
  ----------- ------------------
  Training                 4,800
  Testing                  1,200
  **Total**            **6,000**

The next video is expected to cover GPU use and training on the full
dataset.

------------------------------------------------------------------------

## 4. ANN Architecture

The network in this lesson has three linear layers, with two hidden
layers.

``` text
Input image
28 × 28 pixels
      |
      v
Flatten
784 input features
      |
      v
Linear: 784 -> 128
      |
      v
ReLU
      |
      v
Linear: 128 -> 64
      |
      v
ReLU
      |
      v
Linear: 64 -> 10
      |
      v
10 output scores
(one score per class)
```

  Layer              Input size   Output size Activation
  ---------------- ------------ ------------- -----------------
  Input                     ---           784 ---
  Hidden layer 1            784           128 ReLU
  Hidden layer 2            128            64 ReLU
  Output layer               64            10 None explicitly

### Why are there 10 output neurons?

The dataset has 10 classes. Each output neuron produces a score (logit)
for one class. The predicted class is the index with the highest score.

### Why is there no explicit Softmax layer?

The video uses `nn.CrossEntropyLoss`. In PyTorch, this loss combines a
log-softmax operation with negative log likelihood loss. Therefore, the
model should return raw logits; do not add `nn.Softmax()` before this
loss.

------------------------------------------------------------------------

## 5. Complete Code: Data Preparation

### 5.1 Import libraries

``` python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
```

**What each import is used for:**

-   `torch`: tensors and core PyTorch functionality.
-   `torch.nn`: neural-network layers and loss functions.
-   `torch.optim`: optimizers such as SGD.
-   `Dataset` and `DataLoader`: organize samples and create batches.
-   `pandas`: read the CSV dataset.
-   `numpy`: numerical array operations and random seed.
-   `train_test_split`: split samples into training and test sets.

### 5.2 Set random seeds

``` python
torch.manual_seed(42)
np.random.seed(42)
```

This makes random operations more reproducible, such as selecting the
subset and initializing model parameters. Exact reproducibility can
still depend on the environment and operations being used.

### 5.3 Load the CSV and select a subset

``` python
df = pd.read_csv("fashion-mnist_train.csv")

df_subset = (
    df.sample(n=6000, random_state=42)
      .reset_index(drop=True)
)
```

The transcript describes a CSV with **785 columns**:

-   One label column.
-   784 pixel columns.

`sample(n=6000)` selects 6,000 rows. `reset_index(drop=True)` creates a
fresh sequential index after sampling.

### 5.4 Separate features and labels

``` python
X = df_subset.iloc[:, 1:].values
y = df_subset.iloc[:, 0].values
```

-   `X` contains the 784 pixel values for each image.
-   `y` contains the corresponding class label, from 0 to 9.

Expected shapes:

  Variable   Shape
  ---------- ---------------
  `X`        `(6000, 784)`
  `y`        `(6000,)`

### 5.5 Split into training and testing sets

``` python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
```

`test_size=0.2` reserves 20% for testing and leaves 80% for training.

  Variable    Expected shape
  ----------- ----------------
  `X_train`   `(4800, 784)`
  `X_test`    `(1200, 784)`
  `y_train`   `(4800,)`
  `y_test`    `(1200,)`

### 5.6 Scale pixel values

``` python
X_train = X_train / 255.0
X_test = X_test / 255.0
```

The original pixel values range from 0 to 255. Dividing by 255 maps them
to the range 0.0 to 1.0.

For example:

\[ `\frac{0}{255}`{=tex}=0,`\qquad`{=tex}
`\frac{128}{255}`{=tex}`\approx0.502`{=tex},`\qquad`{=tex}
`\frac{255}{255}`{=tex}=1 \]

This puts the pixel features on a small, consistent scale.

------------------------------------------------------------------------

## 6. Custom Dataset Class

The video creates a custom class by inheriting from PyTorch's `Dataset`.

``` python
class CustomDataset(Dataset):
    def __init__(self, features, labels):
        self.features = torch.tensor(
            features,
            dtype=torch.float32
        )
        self.labels = torch.tensor(
            labels,
            dtype=torch.long
        )

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]
```

### Understand the three methods

**`__init__()` --- Prepare and store the data**

-   Converts features into `torch.float32` tensors.
-   Converts labels into `torch.long` tensors.
-   `float32` is suitable for the network's numerical computations.
-   `long` is the expected class-index dtype for `CrossEntropyLoss`.

**`__len__()` --- Report dataset size**

Returns the number of samples in the dataset. For this training dataset,
it returns 4,800.

**`__getitem__(idx)` --- Return one sample**

Returns a pair:

``` python
(features_for_one_sample, label_for_that_sample)
```

For example, `train_dataset[0]` returns the first sample's 784 features
and its class label.

### Create Dataset objects

``` python
train_dataset = CustomDataset(X_train, y_train)
test_dataset = CustomDataset(X_test, y_test)
```

These objects provide a standard way for PyTorch to access individual
samples.

------------------------------------------------------------------------

## 7. DataLoader and Mini-batches

``` python
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False
)
```

A `Dataset` describes how to retrieve one sample. A `DataLoader` uses
that dataset to deliver batches of samples.

### What does `batch_size=32` mean?

The training set contains 4,800 samples:

\[ `\frac{4800}{32}`{=tex}=150 `\text{ batches}`{=tex} \]

So one complete training epoch contains 150 batches.

The test set contains 1,200 samples:

\[ `\frac{1200}{32}`{=tex}=37.5 \]

That means 38 test batches: 37 batches of 32 and one final batch of 16,
assuming the default `drop_last=False`.

### Why shuffle training data?

`shuffle=True` changes the order of training samples between epochs.
This avoids always presenting the training examples in the same
sequence.

### Why not shuffle test data?

`shuffle=False` keeps test samples in a stable order. This is useful
when matching predictions to their original labels or comparing
evaluation runs.

------------------------------------------------------------------------

## 8. Define the Neural Network with `nn.Module`

``` python
class MyNeuralNet(nn.Module):
    def __init__(self, num_features):
        super(MyNeuralNet, self).__init__()

        self.model = nn.Sequential(
            nn.Linear(num_features, 128),
            nn.ReLU(),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, 10)
        )

    def forward(self, x):
        return self.model(x)
```

### Understand the important parts

**`class MyNeuralNet(nn.Module)`**

The custom model inherits from `nn.Module`, PyTorch's base class for
neural-network modules.

**`super(MyNeuralNet, self).__init__()`**

Initializes the parent `nn.Module`. This enables PyTorch to register and
manage the model's layers and parameters.

**`nn.Sequential(...)`**

Creates a sequence of layers. Data passes through them in the order in
which they are written.

**`nn.Linear(in_features, out_features)`**

A fully connected layer. Each output neuron computes a weighted sum of
the inputs plus a bias.

For this model:

-   `nn.Linear(784, 128)` maps 784 input features to 128 outputs.
-   `nn.Linear(128, 64)` maps 128 outputs to 64.
-   `nn.Linear(64, 10)` maps 64 outputs to 10 class scores.

**`nn.ReLU()`**

Applies the Rectified Linear Unit activation:

\[ ReLU(x)=`\max`{=tex}(0,x) \]

Negative values become zero; positive values remain unchanged.

**`forward(self, x)`**

Defines the forward computation: how input data moves through the
network to produce output scores.

### Expected tensor shapes

For a batch of 32 samples:

  Point in network      Shape
  --------------------- -------------
  Input batch           `(32, 784)`
  After first Linear    `(32, 128)`
  After first ReLU      `(32, 128)`
  After second Linear   `(32, 64)`
  After second ReLU     `(32, 64)`
  After output Linear   `(32, 10)`

The last dimension has 10 values because the model predicts scores for
10 classes.

------------------------------------------------------------------------

## 9. Configure Training

``` python
epochs = 100
learning_rate = 0.1

num_features = X_train.shape[1]

model = MyNeuralNet(num_features)

criterion = nn.CrossEntropyLoss()

optimizer = optim.SGD(
    model.parameters(),
    lr=learning_rate
)
```

### What do these terms mean?

-   **Epoch:** One complete pass through the training dataset.
-   **Learning rate:** Controls the size of the optimizer's parameter
    updates.
-   **Model:** The neural network being trained.
-   **Criterion:** The loss function that measures how far predictions
    are from the correct labels.
-   **Optimizer:** The algorithm that updates the model's learnable
    parameters.

### Why `CrossEntropyLoss`?

This is used for multi-class classification. It compares the model's raw
class scores (logits) with the correct class indices.

For this setup:

-   Model output shape: `(batch_size, 10)`.
-   Target shape: `(batch_size,)`.
-   Target dtype: `torch.long`.
-   Targets are integer class indices from 0 to 9.

**Important:** Pass raw logits to `CrossEntropyLoss`; do not apply
Softmax in the model first.

### Why SGD?

`optim.SGD` applies stochastic gradient descent updates using the
gradients computed during backpropagation. The video uses a learning
rate of `0.1`.

------------------------------------------------------------------------

## 10. Training Loop

``` python
for epoch in range(epochs):
    total_epoch_loss = 0.0

    for batch_features, batch_labels in train_loader:

        # 1. Forward pass
        outputs = model(batch_features)

        # 2. Calculate loss
        loss = criterion(outputs, batch_labels)

        # 3. Clear old gradients
        optimizer.zero_grad()

        # 4. Backpropagation
        loss.backward()

        # 5. Update model parameters
        optimizer.step()

        total_epoch_loss += loss.item()

    # Average loss across batches
    avg_loss = total_epoch_loss / len(train_loader)

    if (epoch + 1) % 10 == 0 or epoch == 0:
        print(
            f"Epoch [{epoch+1}/{epochs}], "
            f"Average Loss: {avg_loss:.4f}"
        )
```

### The five key steps

**Step 1 --- Forward pass**

``` python
outputs = model(batch_features)
```

The current batch is passed through the network. The result is a tensor
of class scores.

**Step 2 --- Calculate loss**

``` python
loss = criterion(outputs, batch_labels)
```

The loss function compares predicted scores with the correct class
labels. A lower loss generally indicates predictions that better match
the targets.

**Step 3 --- Clear previous gradients**

``` python
optimizer.zero_grad()
```

PyTorch accumulates gradients by default. Clearing them prevents
gradients from previous batches from unintentionally carrying into the
next update.

**Step 4 --- Backpropagation**

``` python
loss.backward()
```

Autograd calculates gradients of the loss with respect to the model's
learnable parameters.

In simple terms, it calculates how each parameter contributed to the
current error.

**Step 5 --- Update parameters**

``` python
optimizer.step()
```

SGD uses the calculated gradients and learning rate to update the
model's parameters.

### Why use `loss.item()`?

`loss` is a tensor. `loss.item()` extracts its scalar numerical value as
a regular Python number, allowing it to be added to `total_epoch_loss`.

### Why divide by `len(train_loader)`?

The code calculates the mean of the batch losses for the epoch:

\[ `\text{Average batch loss}`{=tex} =
`\frac{\text{Sum of batch losses}}{\text{Number of batches}}`{=tex} \]

This is the average of batch-level loss values, not a separately
recomputed loss over the entire dataset.

### Training progress reported in the video

The transcript reports approximately:

-   Epoch 1 average loss: **1.32**.
-   Loss decreases over the 100 epochs.

These are reported values from the video, not a guarantee that every run
will produce exactly the same results.

------------------------------------------------------------------------

## 11. Evaluation Loop

After training, the model is evaluated on the held-out test set.

``` python
model.eval()

correct = 0
total = 0

with torch.no_grad():
    for batch_features, batch_labels in test_loader:

        outputs = model(batch_features)

        _, predicted = torch.max(outputs, 1)

        total += batch_labels.size(0)
        correct += (predicted == batch_labels).sum().item()

accuracy = (correct / total) * 100

print(f"Test Accuracy: {accuracy:.2f}%")
```

### `model.eval()`

Switches the model into evaluation mode.

Some layers, such as Dropout and Batch Normalization, behave differently
during training and evaluation. Calling `model.eval()` tells those
layers to use their evaluation behavior.

The architecture in this particular video does not include Dropout or
Batch Normalization, but using evaluation mode is still a good habit.

### `torch.no_grad()`

Disables gradient tracking inside the block.

During evaluation, the model only needs to make predictions. It does not
need to calculate gradients or update parameters. This reduces
unnecessary computation and memory use.

### `torch.max(outputs, 1)`

The model returns 10 scores per sample. `torch.max(outputs, 1)` finds
the largest score along dimension 1 (the class dimension).

It returns two tensors:

1.  Maximum score for each sample.
2.  Index of the maximum score for each sample.

The code uses `_` for the maximum scores because only the predicted
class indices are needed.

### Calculate accuracy

``` python
correct += (predicted == batch_labels).sum().item()
```

-   `predicted == batch_labels` creates a Boolean value for each sample.
-   `.sum()` counts the correct predictions.
-   `.item()` converts that count into a Python number.

Finally:

\[ `\text{Accuracy}`{=tex} =
`\frac{\text{Correct predictions}}{\text{Total predictions}}`{=tex}
`\times 100`{=tex} \]

### Result reported in the video

The transcript reports approximately **83.2% test accuracy** on the
1,200 test images.

This is the result reported in the source video, not a guaranteed result
for a different run, environment, or dataset split.

------------------------------------------------------------------------

## 12. Training Mode vs Evaluation Mode

  -----------------------------------------------------------------------
  Item                    Training                Evaluation
  ----------------------- ----------------------- -----------------------
  Model mode              `model.train()`         `model.eval()`
                          (default for a newly    
                          created model)          

  Gradient calculation    Enabled when needed     Disabled here with
                                                  `torch.no_grad()`

  Backpropagation         Yes                     No

  Optimizer updates       Yes                     No

  Purpose                 Learn parameters        Measure performance
  -----------------------------------------------------------------------

Remember:

-   `model.eval()` changes the behavior of certain layers.
-   `torch.no_grad()` disables gradient tracking.
-   They do different jobs; one does not replace the other.

------------------------------------------------------------------------

## 13. Complete Workflow at a Glance

``` text
Fashion MNIST CSV
       |
       v
Select 6,000 rows
       |
       v
Separate X (pixels) and y (labels)
       |
       v
Train-test split
4,800 train / 1,200 test
       |
       v
Scale pixels to [0, 1]
       |
       v
Custom Dataset objects
       |
       v
DataLoaders (batch size 32)
       |
       v
Define ANN with nn.Module
784 -> 128 -> 64 -> 10
       |
       v
Configure CrossEntropyLoss + SGD
       |
       v
Train for 100 epochs
Forward -> Loss -> Zero gradients
-> Backward -> Optimizer step
       |
       v
Evaluate with model.eval()
and torch.no_grad()
       |
       v
Calculate test accuracy
```

------------------------------------------------------------------------

## 14. Improvement Strategies Mentioned in the Video

The video suggests several ways to try to improve performance beyond the
reported result:

1.  **Train on the full dataset:** Use all approximately 70,000 images,
    with GPU acceleration.
2.  **Try other optimizers:** For example, Adam or RMSprop instead of
    SGD.
3.  **Tune hyperparameters:** Experiment with learning rates and epoch
    counts.
4.  **Try weight initialization methods:** Xavier or He initialization.
5.  **Try regularization and architecture changes:** Dropout, Batch
    Normalization, or deeper network configurations.

These are proposed directions for experimentation. The transcript does
not claim that each change will independently guarantee accuracy above
90%.

------------------------------------------------------------------------

## 15. Important Concepts to Remember

  Concept              Main purpose
  -------------------- ---------------------------------------------------
  Fashion MNIST        Dataset of 28 × 28 grayscale clothing images
  Flattening           Convert each image into 784 input features
  Feature scaling      Map pixel values from 0--255 to 0--1
  `Dataset`            Define how individual samples are retrieved
  `DataLoader`         Deliver samples in batches
  `nn.Module`          Base class for custom PyTorch models
  `nn.Sequential`      Apply layers in sequence
  `nn.Linear`          Fully connected transformation
  ReLU                 Non-linear activation function
  Logits               Raw class scores from the output layer
  `CrossEntropyLoss`   Loss function for multi-class classification
  SGD                  Optimizer that updates parameters using gradients
  `zero_grad()`        Clear accumulated gradients
  `backward()`         Calculate gradients
  `step()`             Update model parameters
  `eval()`             Switch layers to evaluation behavior
  `no_grad()`          Disable gradient tracking
  Accuracy             Percentage of correct predictions

------------------------------------------------------------------------

## 16. Self-Assessment Questions

Try answering these without looking at the notes.

1.  Why does a 28 × 28 image become 784 input features?
2.  Why are the features converted to `torch.float32`?
3.  Why are the class labels converted to `torch.long`?
4.  What is the difference between a `Dataset` and a `DataLoader`?
5.  With 4,800 training samples and a batch size of 32, how many batches
    are there in one epoch?
6.  Why is `shuffle=True` used for the training loader?
7.  What does `nn.Linear(784, 128)` do?
8.  Why does this network have 10 output neurons?
9.  Why does the model return logits instead of applying Softmax itself?
10. What does `loss.backward()` calculate?
11. Why do we call `optimizer.zero_grad()` before `loss.backward()`?
12. What does `optimizer.step()` do?
13. What is the difference between `model.eval()` and `torch.no_grad()`?
14. How is test accuracy calculated?

### Answer key

1.  Because (28 `\times 28`{=tex} = 784) pixel values.
2.  Neural-network calculations use floating-point feature values.
3.  `CrossEntropyLoss` expects class-index targets as integer values of
    type `torch.long`.
4.  A Dataset defines how to retrieve one sample; a DataLoader batches
    and iterates over samples.
5.  150 batches.
6.  To vary the order in which training samples are presented.
7.  It maps 784 input values to 128 output values.
8.  There are 10 target classes.
9.  `CrossEntropyLoss` performs the log-softmax-related operation
    internally.
10. Gradients of the loss with respect to learnable parameters.
11. PyTorch accumulates gradients, so old gradients must be cleared
    before the new batch's gradients are calculated.
12. It updates the model parameters using the gradients.
13. `eval()` changes the behavior of certain layers; `no_grad()`
    disables gradient tracking.
14. Correct predictions divided by total predictions, multiplied by 100.
------------------------------------------------------------------------


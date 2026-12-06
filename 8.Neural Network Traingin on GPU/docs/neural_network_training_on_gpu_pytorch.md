# Neural Network Training on GPU -- PyTorch

## 1. Introduction

In the previous lesson, a neural network was created and trained using
PyTorch on the Fashion MNIST dataset. The model achieved approximately
**83% accuracy** using a subset of the training data.

This lesson explains how to:

1.  Check whether a GPU is available.
2.  Move the neural network model to the GPU.
3.  Move training batches to the GPU.
4.  Move evaluation batches to the GPU.
5.  Use a larger batch size and DataLoader's `pin_memory` option.
6.  Train on more of the dataset and evaluate the result.

### Why use a GPU?

A CPU is a general-purpose processor. A GPU is designed to perform many
operations in parallel, which makes it useful for the large tensor and
matrix computations common in deep learning.

The video uses Fashion MNIST as its example:

-   The dataset contains approximately **70,000 images**.
-   The transcript describes **60,000 training images** and **10,000
    test images**.
-   In the previous lesson, the instructor used a subset of
    approximately **6,000 images** for training on the CPU.
-   In this lesson, the instructor moves to GPU training and uses a much
    larger portion of the training data.

The transcript later refers to approximately **48,000 training
examples** being used in the run. This is the figure reported during the
video; the transcript does not explain the precise split that produces
it.

------------------------------------------------------------------------

## 2. Step 1 --- Check GPU availability

Before training, check whether a CUDA-compatible GPU is available to
PyTorch.

``` python
import torch

device = torch.device(
    'cuda' if torch.cuda.is_available() else 'cpu'
)

print(device)
```

### Understand each part

  -----------------------------------------------------------------------
  Code                                Meaning
  ----------------------------------- -----------------------------------
  `torch.cuda.is_available()`         Checks whether CUDA GPU support is
                                      available to PyTorch.

  `'cuda'`                            Selects the CUDA device when
                                      available.

  `'cpu'`                             Selects the CPU when CUDA is
                                      unavailable.

  `torch.device(...)`                 Creates a device object describing
                                      where computations should run.

  `device`                            Stores the selected device for
                                      later use.
  -----------------------------------------------------------------------

### How the conditional expression works

``` python
'cuda' if torch.cuda.is_available() else 'cpu'
```

This is Python's conditional expression:

-   If `torch.cuda.is_available()` returns `True`, the result is
    `'cuda'`.
-   Otherwise, the result is `'cpu'`.

Using a `device` variable makes the rest of the code portable: the same
model and training code can select the available device.

**Important:** This check concerns CUDA availability. It does not mean
every GPU from every manufacturer is automatically usable through CUDA.

------------------------------------------------------------------------

## 3. Prepare the dataset

The transcript says that the earlier dataset preparation steps remain
the same. They include:

-   Loading the Fashion MNIST data.
-   Separating features (`X`) and labels (`y`).
-   Splitting the data into training and testing sets.
-   Scaling the features.
-   Creating a custom Dataset class.
-   Creating training and testing Dataset objects.

The video pauses at this point because the model and batches need
device-related changes.

The transcript does not provide the complete dataset-preparation code in
the supplied text, so these notes do not invent that code.

------------------------------------------------------------------------

## 4. Step 2 --- Move the model to the GPU

After creating the model, move it to the selected device.

``` python
model = Model(num_features)

model = model.to(device)
```

### What does `model.to(device)` do?

A newly created model normally has its parameters on the CPU. Calling
`.to(device)` moves the model's parameters (and applicable buffers) to
the selected device.

For example:

-   If `device` is `'cuda'`, the model is moved to the CUDA GPU.
-   If `device` is `'cpu'`, the model remains on the CPU.

### Key point

Moving the model does **not** automatically move the input data. The
model and the tensors used in its computations must be placed on
compatible devices.

------------------------------------------------------------------------

## 5. Step 3 --- Move training batches to the GPU

A DataLoader supplies batches of features and labels to the training
loop. The transcript adds device transfers inside the inner training
loop.

``` python
for batch_features, batch_labels in train_loader:

    batch_features = batch_features.to(device)
    batch_labels = batch_labels.to(device)

    # Forward pass
    y_pred = model(batch_features)

    # Continue with loss calculation,
    # backpropagation, and optimizer update
```

### Why move both tensors?

-   `batch_features` contains the input values supplied to the model.
-   `batch_labels` contains the correct targets used to calculate the
    loss.

If the model is on the GPU but the input batch remains on the CPU, a
computation involving them can fail with a device mismatch error.

The labels must also be on a compatible device when they are used in
loss calculation.

### What does `.to(device)` mean?

``` python
batch_features = batch_features.to(device)
```

This creates a tensor on the requested device and assigns it back to
`batch_features`.

The same operation is performed for `batch_labels`.

------------------------------------------------------------------------

## 6. Step 4 --- Move evaluation batches to the GPU

The evaluation loop needs the same device-transfer operation. The
transcript explicitly says to repeat the batch transfer in the
evaluation code.

``` python
model.eval()

with torch.no_grad():

    for batch_features, batch_labels in test_loader:

        batch_features = batch_features.to(device)
        batch_labels = batch_labels.to(device)

        y_pred = model(batch_features)

        # Continue with evaluation calculations
```

### Why are these two lines used?

**`model.eval()`**

Sets the model to evaluation mode. This matters for layers whose
behavior differs between training and evaluation, such as dropout and
batch normalization.

**`torch.no_grad()`**

Disables gradient recording for the enclosed operations. Evaluation
generally does not need gradients because it does not update model
parameters.

### Training versus evaluation

  -----------------------------------------------------------------------
  Training loop                       Evaluation loop
  ----------------------------------- -----------------------------------
  Uses training batches               Uses test/evaluation batches

  Performs forward propagation        Performs forward propagation

  Calculates loss                     Calculates evaluation metrics

  Performs backpropagation            Does not perform backpropagation

  Updates model parameters            Does not update model parameters

  Moves batches to the selected       Moves batches to the selected
  device                              device
  -----------------------------------------------------------------------

The code above is a device-placement illustration, not a complete
training or evaluation function.

------------------------------------------------------------------------

## 7. Step 5 --- Consider a larger batch size

The instructor suggests trying larger batch sizes when the GPU has
enough memory.

The video uses a batch size of **32** and suggests trying:

-   `64`
-   `128`

### What is a batch size?

A batch is the group of training examples processed together in one
iteration of the training loop.

For example, if the batch size is 32, the model processes 32 examples in
one batch before the next batch is loaded.

### Why try a larger batch?

The instructor suggests larger batches as a way to make better use of
the GPU, when possible.

However, the GPU must have enough memory for the model, the batch, and
the computations. A larger batch is not guaranteed to be faster or
better in every situation.

------------------------------------------------------------------------

## 8. Step 6 --- Use `pin_memory=True` in the DataLoader

The video also recommends trying the DataLoader's `pin_memory` setting.

Example:

``` python
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
    pin_memory=True
)
```

The same setting can be considered for the test DataLoader.

### What is pinned memory?

The transcript explains two kinds of host memory:

-   **Pageable memory:** ordinary memory in which data is commonly held.
-   **Pinned memory:** memory that is page-locked, so it cannot be paged
    out in the usual way while pinned.

The video describes the data-transfer path as:

1.  Data is held in ordinary pageable memory.
2.  It is copied into pinned memory.
3.  It is transferred from pinned memory to the GPU.

Using pinned memory can help speed up CPU-to-GPU data transfers,
particularly in workloads where data transfer is a bottleneck.

### When might it help?

The instructor recommends trying it especially with large datasets. The
transcript notes that the speed benefit may not be very noticeable in
every small example.

**Important:** `pin_memory=True` does not move the dataset permanently
into GPU memory. It configures the DataLoader's host-memory behavior to
support transfers to the GPU.

------------------------------------------------------------------------

## 9. Complete GPU training workflow

The video's central workflow can be summarized as follows:

### Step 1 --- Select a device

``` python
device = torch.device(
    'cuda' if torch.cuda.is_available() else 'cpu'
)
```

### Step 2 --- Create the model and move it

``` python
model = Model(num_features)
model = model.to(device)
```

### Step 3 --- Move training batches

``` python
for batch_features, batch_labels in train_loader:

    batch_features = batch_features.to(device)
    batch_labels = batch_labels.to(device)

    # Forward pass, loss, backward pass, optimizer step
```

### Step 4 --- Move evaluation batches

``` python
model.eval()

with torch.no_grad():

    for batch_features, batch_labels in test_loader:

        batch_features = batch_features.to(device)
        batch_labels = batch_labels.to(device)

        # Forward pass and evaluation metrics
```

### Device-placement checklist

-   [ ] Check whether CUDA is available.
-   [ ] Store the selected device in `device`.
-   [ ] Move the model to `device`.
-   [ ] Move training features to `device`.
-   [ ] Move training labels to `device`.
-   [ ] Move evaluation features to `device`.
-   [ ] Move evaluation labels to `device`.

------------------------------------------------------------------------

## 10. Results reported in the video

After training, the instructor reports:

-   Training for **100 epochs**.
-   A loss of approximately **0.06**.
-   An accuracy of approximately **89%**.
-   The previous CPU/subset result was approximately **83%**.
-   The reported improvement was approximately **6 percentage points**.

  -----------------------------------------------------------------------
  Measurement                   Previous lesson               This lesson
  ------------------- ------------------------- -------------------------
  Training data       Approximately 6,000-image      Larger training set;
                                         subset      approximately 48,000
                                                       examples mentioned

  Accuracy                    Approximately 83%         Approximately 89%

  Reported                                  ---           Approximately 6
  improvement                                           percentage points
  -----------------------------------------------------------------------

### Important interpretation

The result improved after the instructor used a much larger amount of
training data and trained on a GPU.

The transcript does **not** establish that the GPU alone caused the
accuracy improvement. The amount of training data also changed.

A GPU primarily helps with computation speed. Using more training data
can affect the model's ability to learn and therefore its accuracy.

------------------------------------------------------------------------

## 11. Important terms

  -----------------------------------------------------------------------
  Term                                Meaning
  ----------------------------------- -----------------------------------
  CPU                                 General-purpose central processor

  GPU                                 Processor designed for highly
                                      parallel computations

  CUDA                                NVIDIA's parallel computing
                                      platform used by PyTorch for
                                      supported NVIDIA GPUs

  Device                              The location where a tensor or
                                      model runs, such as CPU or CUDA

  Tensor                              PyTorch's multidimensional data
                                      structure

  Batch                               A group of examples processed
                                      together

  Batch size                          Number of examples in one batch

  Epoch                               One complete pass through the
                                      training dataset

  DataLoader                          Loads and supplies batches from a
                                      Dataset

  Pinned memory                       Page-locked host memory that can
                                      support more efficient GPU data
                                      transfers

  Evaluation mode                     Model mode selected using
                                      `model.eval()`

  No-grad mode                        Context selected using
                                      `torch.no_grad()` to avoid gradient
                                      recording
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## 12. Common mistakes to avoid

### Mistake 1 --- Moving only the model

``` python
model = model.to(device)
```

This moves the model, but not the input batches. Move the batches too.

### Mistake 2 --- Moving training batches but forgetting evaluation batches

The evaluation loop also needs device-compatible tensors.

### Mistake 3 --- Mixing CPU and GPU tensors

Tensors used together in a computation must be on compatible devices.
Otherwise, PyTorch may report a device mismatch error.

### Mistake 4 --- Assuming `pin_memory=True` moves data to the GPU

Pinned memory is host memory. It can help with transfers; it is not GPU
memory.

### Mistake 5 --- Assuming a larger batch size is always better

The instructor suggests trying 64 or 128 if memory permits. The best
batch size depends on the available hardware and workload.

------------------------------------------------------------------------

## 13. Final summary

The main lesson is that GPU training in PyTorch requires device
placement in three places:

1.  **Device selection:** determine whether CUDA is available.
2.  **Model placement:** move the neural network to the selected device.
3.  **Batch placement:** move both features and labels to that same
    device in the training and evaluation loops.

The instructor additionally recommends experimenting with larger batch
sizes and enabling `pin_memory=True` in the DataLoader.

The video reports an increase from approximately 83% to 89% accuracy
while using a larger portion of Fashion MNIST and training on a GPU.

### Most important code to remember

``` python
# 1. Select device
device = torch.device(
    'cuda' if torch.cuda.is_available() else 'cpu'
)

# 2. Move model
model = model.to(device)

# 3. Move training batch
batch_features = batch_features.to(device)
batch_labels = batch_labels.to(device)

# 4. Move evaluation batch
batch_features = batch_features.to(device)
batch_labels = batch_labels.to(device)
```

# PyTorch Tensors 


## 1. What is a Tensor?

A **tensor** is a specialized multidimensional array designed for
mathematical and computational efficiency.

In simple terms:

-   A 1D array is a vector.
-   A 2D array is a matrix.
-   Arrays with more dimensions are generally represented as tensors.

A tensor's **dimension** tells us how many directions or axes it spans.

### Tensor dimensions and examples

  Dimension   Common name   Example
  ----------- ------------- -----------------------------------------------
  0D          Scalar        A single number such as `7`
  1D          Vector        A sequence of numbers
  2D          Matrix        A grid of numbers
  3D          3D tensor     An RGB image represented using three channels
  4D          4D tensor     A batch of RGB images
  5D          5D tensor     A batch of video clips

### 1.1 Zero-dimensional tensor (scalar)

A scalar contains one value and has no axes.

``` python
import torch

scalar = torch.tensor(7)
print(scalar)
print(scalar.ndim)   # 0
print(scalar.shape)  # torch.Size([])
```

**Deep learning example:** A loss function commonly produces one scalar
value representing the difference between predictions and actual
targets.

### 1.2 One-dimensional tensor (vector)

A vector contains values along one axis.

``` python
vector = torch.tensor([10, 20, 30, 40])
print(vector.ndim)   # 1
print(vector.shape)  # torch.Size([4])
```

**Deep learning example:** A word embedding represents a word as a
vector of numbers. Word2Vec and GloVe are examples mentioned in the
lecture.

### 1.3 Two-dimensional tensor (matrix)

A matrix contains rows and columns.

``` python
matrix = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
])

print(matrix.ndim)   # 2
print(matrix.shape)  # torch.Size([2, 3])
```

**Deep learning example:** A grayscale image can be represented as a 2D
grid of pixel values.

### 1.4 Three-dimensional tensor

An RGB image can be represented using three channels:

-   Red
-   Green
-   Blue

Each channel is a 2D grid of values. Together, the three channel
matrices form a 3D tensor.

For example, an image with height `256`, width `256`, and three color
channels can have shape:

``` python
(256, 256, 3)
```

The exact axis order depends on the data convention being used.

### 1.5 Four-dimensional tensor

A batch of RGB images can be represented by a 4D tensor.

For example, a batch containing 32 images, each of size 128 × 128 with
three color channels, can use this channel-last shape:

``` python
(32, 128, 128, 3)
```

The first dimension represents the batch size.

### 1.6 Five-dimensional tensor

Video data can be represented as a sequence of image frames.

A video consists of multiple frames, and each frame is an image. A batch
of videos therefore adds dimensions for the batch and the sequence of
frames.

The lecture's example uses:

``` python
(10, 16, 64, 64, 3)
```

This represents:

-   10 videos in the batch
-   16 frames per video
-   64 × 64 pixels per frame
-   3 color channels per frame

This is a channel-last representation.

------------------------------------------------------------------------

## 2. Why are tensors important in deep learning?

The lecture explains three major reasons.

### 2.1 Efficient mathematical operations

Neural networks repeatedly perform mathematical operations such as:

-   Addition
-   Multiplication
-   Matrix multiplication
-   Dot products

Tensors provide a convenient way to perform these operations on
multidimensional data.

### 2.2 Representing real-world data

Deep learning works with different kinds of data:

  Data type         Tensor representation
  ----------------- ------------------------------
  Text              Numbers or embedding vectors
  Grayscale image   2D tensor
  RGB image         3D tensor
  Batch of images   4D tensor
  Video batches     5D tensor

Model parameters, such as weights and biases, are also represented using
tensors.

### 2.3 Hardware acceleration

PyTorch tensors can run on supported hardware such as:

-   CPU
-   GPU

GPUs contain many processing cores and can perform suitable operations
in parallel. This can make large tensor computations much faster than
running them on a CPU.

The lecture uses element-wise matrix addition as a simplified example:
different GPU processing units can work on different elements at the
same time.

**Important:** The actual speed improvement depends on the hardware,
operation, data size, and other factors. A large speedup is not
guaranteed for every operation.

------------------------------------------------------------------------

## 3. Where are tensors used in deep learning?

The lecture identifies four important places.

1.  **Training data:** Images, text, and other input data are
    represented as tensors.
2.  **Weights and biases:** Model parameters are stored as tensors.
3.  **Mathematical operations:** Operations such as matrix
    multiplication and activation functions operate on tensors.
4.  **Training process:** Both the forward pass and backpropagation
    involve tensor operations. Gradients are also represented using
    tensors.

In short, tensors are involved throughout the deep learning workflow.

------------------------------------------------------------------------

## 4. Checking the PyTorch installation and GPU

### 4.1 Check the installed PyTorch version

``` python
import torch

print(torch.__version__)
```

This displays the installed PyTorch version.

### 4.2 Check GPU availability

``` python
print(torch.cuda.is_available())
```

-   `True`: CUDA GPU support is available to PyTorch.
-   `False`: CUDA GPU support is not currently available.

### 4.3 Get the GPU device name

``` python
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
```

The argument `0` refers to the first CUDA GPU.

### 4.4 Select CPU or GPU automatically

``` python
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(device)
```

This selects CUDA when it is available; otherwise, it selects the CPU.

------------------------------------------------------------------------

## 5. Creating tensors in PyTorch

The lecture covers several commonly used tensor-creation methods.

### 5.1 `torch.empty()`

Creates a tensor with the requested shape and allocates memory, but does
not initialize its values.

``` python
x = torch.empty(2, 3)
print(x)
```

The displayed values may look random because the memory can contain
values left over from previous use. They are **not guaranteed to be
random numbers**.

Use `torch.empty()` when you intend to fill the tensor before reading
its values.

### 5.2 `torch.zeros()`

Creates a tensor filled with zeros.

``` python
x = torch.zeros(2, 3)
print(x)
```

Output:

``` text
tensor([[0., 0., 0.],
        [0., 0., 0.]])
```

**Example use:** Initializing bias values to zero, as described in the
lecture.

### 5.3 `torch.ones()`

Creates a tensor filled with ones.

``` python
x = torch.ones(2, 3)
print(x)
```

### 5.4 `torch.rand()`

Creates a tensor containing random values sampled from a uniform
distribution between 0 and 1.

``` python
x = torch.rand(2, 3)
print(x)
```

Each call can produce different values.

### 5.5 `torch.manual_seed()`

A seed helps make random-number generation reproducible.

``` python
torch.manual_seed(100)

x = torch.rand(2, 3)
print(x)
```

When the same seed and same sequence of random operations are used in
the same environment, the generated values can be reproduced.

This is useful when comparing experiments or sharing code with another
person.

### 5.6 `torch.tensor()`

Creates a tensor from supplied data, such as a Python list.

``` python
x = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
])

print(x)
```

Use this when you already have the values you want to store.

### 5.7 `torch.arange()`

Creates values over a range using a specified step.

``` python
x = torch.arange(0, 10)
print(x)
```

With a step of 2:

``` python
x = torch.arange(0, 10, 2)
print(x)
```

The stop value is excluded, just as with Python's `range()`.

### 5.8 `torch.linspace()`

Creates a specified number of evenly spaced values between a start and
an end value.

``` python
x = torch.linspace(0, 10, 10)
print(x)
```

Here:

-   `0` is the starting value.
-   `10` is the ending value.
-   The final `10` is the number of values to generate.

**Evenly spaced** means the gap between consecutive values is the same.

### 5.9 `torch.eye()`

Creates an identity matrix.

``` python
x = torch.eye(3)
print(x)
```

An identity matrix has:

-   `1` on the main diagonal.
-   `0` everywhere else.

### 5.10 `torch.full()`

Creates a tensor filled with a specified value.

``` python
x = torch.full((3, 3), 5)
print(x)
```

Every element in this tensor is `5`.

------------------------------------------------------------------------

## 6. Finding a tensor's shape and dimensions

### 6.1 The `.shape` attribute

Returns the size of each dimension.

``` python
x = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
])

print(x.shape)
```

Output:

``` text
torch.Size([2, 3])
```

This means:

-   2 rows
-   3 columns

### 6.2 The `.ndim` attribute

Returns the number of dimensions.

``` python
print(x.ndim)  # 2
```

### 6.3 The `.size()` method

Also returns the tensor's shape.

``` python
print(x.size())
```

------------------------------------------------------------------------

## 7. Creating tensors with the same shape

Sometimes you need a new tensor with the same shape as an existing
tensor.

PyTorch provides methods ending in `_like`.

``` python
x = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
])
```

### 7.1 `torch.empty_like()`

``` python
a = torch.empty_like(x)
```

Creates an uninitialized tensor with the same shape as `x`.

### 7.2 `torch.zeros_like()`

``` python
a = torch.zeros_like(x)
```

Creates a zero-filled tensor with the same shape as `x`.

### 7.3 `torch.ones_like()`

``` python
a = torch.ones_like(x)
```

Creates a one-filled tensor with the same shape as `x`.

### 7.4 `torch.rand_like()`

``` python
a = torch.rand_like(x)
```

Creates a random tensor with the same shape as `x`, when the requested
dtype is supported.

The lecture demonstrates a dtype issue: if `x` is an integer tensor,
`rand_like(x)` may fail because the random values generated by this
operation require a floating-point dtype.

Specify a floating-point dtype explicitly:

``` python
a = torch.rand_like(x, dtype=torch.float32)
```

------------------------------------------------------------------------

## 8. Data types in PyTorch

A tensor's data type determines what kind of values it stores.

Examples include:

-   Integer types
-   Floating-point types
-   Boolean
-   Complex numbers
-   Unsigned integers

### 8.1 Check a tensor's data type

Use `.dtype`.

``` python
x = torch.tensor([1, 2, 3])

print(x.dtype)
```

### 8.2 Specify the data type while creating a tensor

Use the `dtype` argument.

``` python
x = torch.tensor(
    [1.0, 2.0, 3.0],
    dtype=torch.int32
)

print(x)
print(x.dtype)
```

You can also create a floating-point tensor explicitly:

``` python
x = torch.tensor(
    [1, 2, 3],
    dtype=torch.float32
)
```

### 8.3 Change an existing tensor's data type

Use `.to()`.

``` python
x = torch.tensor([1, 2, 3])

y = x.to(torch.float32)

print(y)
print(y.dtype)
```

The converted tensor `y` contains floating-point values.

------------------------------------------------------------------------

## 9. Mathematical operations on tensors

The lecture groups mathematical operations into several categories.

### 9.1 Scalar operations

A scalar operation combines a tensor with a single number.

``` python
x = torch.tensor([
    [10, 20],
    [30, 40]
])

print(x + 2)
print(x - 2)
print(x * 2)
print(x / 2)
```

The scalar operation is applied to every element.

Other examples:

``` python
print(x // 3)  # Integer/floor division
print(x % 2)   # Remainder
print(x ** 2)  # Power
```

### 9.2 Element-wise operations

Element-wise operations work on corresponding elements of two tensors.

``` python
a = torch.tensor([
    [1, 2],
    [3, 4]
])

b = torch.tensor([
    [5, 6],
    [7, 8]
])

print(a + b)
print(a - b)
print(a * b)
print(a / b)
```

For these examples, both tensors have the same shape.

Each element in `a` is operated on with the corresponding element in
`b`.

### 9.3 Other element-wise functions

#### Absolute value --- `torch.abs()`

Returns the absolute value of each element.

``` python
x = torch.tensor([1, -2, 3, -4])

print(torch.abs(x))
```

#### Negation

Changes the sign of each element.

``` python
print(torch.neg(x))
```

#### Rounding --- `torch.round()`

Rounds values to the nearest integer.

``` python
x = torch.tensor([1.9, 2.3, 3.7, 4.4])

print(torch.round(x))
```

#### Ceiling --- `torch.ceil()`

Rounds each value upward to the next integer.

``` python
print(torch.ceil(x))
```

#### Floor --- `torch.floor()`

Rounds each value downward to the previous integer.

``` python
print(torch.floor(x))
```

#### Clamp --- `torch.clamp()`

Restricts values to a specified range.

``` python
x = torch.tensor([1, 2, 3, 4, 5])

print(torch.clamp(x, min=2, max=4))
```

Values below 2 become 2, and values above 4 become 4.

------------------------------------------------------------------------

## 10. Reduction operations

A **reduction operation** summarizes values from a tensor, often
producing a smaller tensor or a single value.

Consider:

``` python
x = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
], dtype=torch.float32)
```

### 10.1 Sum --- `torch.sum()`

``` python
print(torch.sum(x))
```

Adds all elements and returns one value.

You can also reduce along a dimension:

``` python
print(torch.sum(x, dim=0))
print(torch.sum(x, dim=1))
```

For a 2D tensor:

-   `dim=0` reduces across rows and returns one result per column.
-   `dim=1` reduces across columns and returns one result per row.

For this example:

``` text
dim=0 -> tensor([5., 7., 9.])
dim=1 -> tensor([ 6., 15.])
```

### 10.2 Mean --- `torch.mean()`

Calculates the average.

``` python
print(torch.mean(x))
print(torch.mean(x, dim=0))
print(torch.mean(x, dim=1))
```

### 10.3 Median --- `torch.median()`

Returns the median value.

``` python
print(torch.median(x))
```

### 10.4 Maximum and minimum

``` python
print(torch.max(x))
print(torch.min(x))
```

### 10.5 Product --- `torch.prod()`

Multiplies the elements.

``` python
print(torch.prod(x))
```

### 10.6 Standard deviation and variance

``` python
print(torch.std(x))
print(torch.var(x))
```

These measure the spread of values.

### 10.7 Argmax and argmin

These return the index of the maximum or minimum value.

``` python
print(torch.argmax(x))
print(torch.argmin(x))
```

By default, these operate on the flattened tensor. You can also provide
a dimension.

------------------------------------------------------------------------

## 11. Matrix operations

The lecture introduces several matrix-related operations.

### 11.1 Matrix multiplication --- `torch.matmul()`

``` python
a = torch.tensor([
    [1, 2],
    [3, 4]
])

b = torch.tensor([
    [5, 6],
    [7, 8]
])

print(torch.matmul(a, b))
```

Matrix multiplication is different from element-wise multiplication.

### 11.2 `torch.mm()`

Performs matrix multiplication for two 2D tensors.

``` python
print(torch.mm(a, b))
```

### 11.3 Dot product --- `torch.dot()`

Calculates the dot product of two 1D tensors.

``` python
a = torch.tensor([1, 2, 3])
b = torch.tensor([4, 5, 6])

print(torch.dot(a, b))
```

### 11.4 Transpose

Transpose swaps the rows and columns of a 2D tensor.

``` python
x = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
])

print(x.T)
```

You can also use:

``` python
print(torch.transpose(x, 0, 1))
```

### 11.5 Determinant --- `torch.det()`

Calculates the determinant of a square matrix.

``` python
x = torch.tensor([
    [1.0, 2.0],
    [3.0, 4.0]
])

print(torch.det(x))
```

### 11.6 Inverse --- `torch.inverse()`

Calculates the inverse of an invertible square matrix.

``` python
print(torch.inverse(x))
```

------------------------------------------------------------------------

## 12. Comparison operations

Tensors support comparisons such as:

-   Greater than (`>`)
-   Less than (`<`)
-   Equal to (`==`)
-   Not equal to (`!=`)

Example:

``` python
a = torch.tensor([1, 2, 3, 4])
b = torch.tensor([2, 2, 2, 2])

print(a > b)
print(a < b)
print(a == b)
print(a != b)
```

These comparisons return Boolean tensors.

------------------------------------------------------------------------

## 13. Special mathematical and activation functions

The lecture also introduces commonly used functions.

``` python
x = torch.tensor([1.0, 2.0, 3.0])
```

  ---------------------------------------------------------------------------
  Function                PyTorch operation           Purpose
  ----------------------- --------------------------- -----------------------
  Logarithm               `torch.log(x)`              Natural logarithm

  Exponential             `torch.exp(x)`              Exponential function

  Square root             `torch.sqrt(x)`             Square root

  Sigmoid                 `torch.sigmoid(x)`          Sigmoid activation

  Softmax                 `torch.softmax(x, dim=0)`   Converts values into
                                                      probabilities along a
                                                      dimension

  ReLU                    `torch.relu(x)`             Replaces negative
                                                      values with zero
  ---------------------------------------------------------------------------

Example:

``` python
print(torch.log(x))
print(torch.exp(x))
print(torch.sqrt(x))
print(torch.sigmoid(x))
print(torch.softmax(x, dim=0))
print(torch.relu(x))
```

------------------------------------------------------------------------

## 14. In-place operations

An **in-place operation** modifies the existing tensor instead of
creating a separate result tensor.

The lecture points out that many in-place PyTorch operations end with an
underscore (`_`).

Example:

``` python
x = torch.tensor([1, 2, 3])

x.add_(5)

print(x)
```

The original tensor is modified.

Compare this with an ordinary operation:

``` python
x = torch.tensor([1, 2, 3])

y = x + 5
```

Here, the result is assigned to `y`; `x` is not modified by the
addition.

In-place operations can reduce additional memory allocations, but they
should be used carefully, especially when tensors are involved in
autograd computations.

------------------------------------------------------------------------

## 15. Cloning and copying tensors

The lecture explains the difference between assigning a tensor to
another variable and cloning it.

### 15.1 Assignment creates another reference

``` python
a = torch.tensor([1, 2, 3])

b = a

b[0] = 100

print(a)
print(b)
```

Both variables refer to the same tensor object. Changing the tensor
through `b` is therefore visible through `a`.

### 15.2 `torch.clone()` creates a copy

``` python
a = torch.tensor([1, 2, 3])

b = torch.clone(a)

b[0] = 100

print(a)
print(b)
```

Now `b` is a separate tensor with its own data storage, so changing its
values does not change `a`.

**Remember:**

-   `b = a` → another reference to the same tensor.
-   `b = torch.clone(a)` → a separate copy of the tensor data.

------------------------------------------------------------------------

## 16. GPU acceleration in PyTorch

PyTorch allows tensors to be moved between CPU and GPU.

### 16.1 Check GPU availability

``` python
import torch

print(torch.cuda.is_available())
```

### 16.2 Select a device

``` python
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
```

### 16.3 Create a tensor directly on the selected device

``` python
x = torch.rand(3, 3, device=device)

print(x.device)
```

### 16.4 Move an existing tensor to the device

``` python
x = torch.rand(3, 3)

x = x.to(device)

print(x.device)
```

### 16.5 Why does the device matter?

Large tensor operations can benefit from GPU parallel processing.

For example, matrix multiplication on a supported GPU can be faster than
on a CPU, particularly for sufficiently large workloads.

**Important:** Tensors generally need to be on compatible devices to
participate in the same operation. For example, do not directly combine
a CPU tensor and a CUDA tensor in an ordinary operation.

------------------------------------------------------------------------

## 17. Reshaping tensors

Reshaping changes the organization or dimensions of a tensor.

It is important to understand that changing a tensor's shape does not
necessarily change the number of elements.

### 17.1 `reshape()`

Changes the tensor's shape while preserving its elements.

``` python
x = torch.arange(1, 7)

y = x.reshape(2, 3)

print(y)
print(y.shape)
```

The original tensor has 6 elements, and the new shape `2 × 3` also
contains 6 elements.

### 17.2 `flatten()`

Flattens a tensor into a 1D tensor.

``` python
x = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
])

y = x.flatten()

print(y)
```

Result:

``` text
tensor([1, 2, 3, 4, 5, 6])
```

### 17.3 `permute()`

Rearranges the order of dimensions.

For example:

``` python
x = torch.rand(4, 2, 3)

y = x.permute(2, 1, 0)

print(x.shape)  # torch.Size([4, 2, 3])
print(y.shape)  # torch.Size([3, 2, 4])
```

The arguments `(2, 1, 0)` specify the new order of the original axes:

-   New dimension 0 comes from old dimension 2.
-   New dimension 1 comes from old dimension 1.
-   New dimension 2 comes from old dimension 0.

`permute()` changes the dimension order, not the underlying values
themselves.

### 17.4 `unsqueeze()`

Adds a dimension of size 1 at the specified position.

``` python
x = torch.tensor([1, 2, 3])

y = x.unsqueeze(0)

print(x.shape)  # torch.Size([3])
print(y.shape)  # torch.Size([1, 3])
```

Another example:

``` python
y = x.unsqueeze(1)

print(y.shape)  # torch.Size([3, 1])
```

The number of elements stays the same. Only the shape gains an extra
dimension.

### 17.5 `squeeze()`

Removes dimensions whose size is 1.

``` python
x = torch.tensor([[
    [1, 2, 3]
]])

print(x.shape)  # torch.Size([1, 1, 3])

y = x.squeeze()

print(y.shape)  # torch.Size([3])
```

**Important:** `squeeze()` removes dimensions, not the values inside the
tensor. A dimension is removable when its size is exactly 1.

You can also specify which dimension to squeeze:

``` python
y = x.squeeze(0)
```

If the selected dimension does not have size 1, it is not removed.

### 17.6 `view()`

Returns a tensor with a different shape, provided the requested shape is
compatible with the tensor's layout.

``` python
x = torch.arange(1, 7)

y = x.view(2, 3)

print(y)
```

`view()` is commonly used when the tensor has a compatible memory
layout. `reshape()` is more flexible because it can return a view or
make a copy when needed.

------------------------------------------------------------------------

## 18. NumPy interoperability

PyTorch and NumPy can work together.

### 18.1 Convert a NumPy array into a PyTorch tensor

Use `torch.from_numpy()`.

``` python
import numpy as np
import torch

numpy_array = np.array([1, 2, 3, 4])

tensor = torch.from_numpy(numpy_array)

print(tensor)
```

For compatible CPU arrays and dtypes, the NumPy array and tensor share
the same underlying memory.

That means modifying one can affect the other.

### 18.2 Convert a PyTorch tensor into a NumPy array

Use `.numpy()`.

``` python
tensor = torch.tensor([1, 2, 3, 4])

numpy_array = tensor.numpy()

print(numpy_array)
```

For a tensor that requires gradients, detach it first:

``` python
numpy_array = tensor.detach().numpy()
```

For a CUDA tensor, move it to the CPU before converting:

``` python
numpy_array = tensor.cpu().detach().numpy()
```

------------------------------------------------------------------------

## 19. Quick revision table

  -----------------------------------------------------------------------
  Concept                 PyTorch syntax          What it does
  ----------------------- ----------------------- -----------------------
  Empty tensor            `torch.empty()`         Allocates uninitialized
                                                  memory

  Zeros                   `torch.zeros()`         Creates a zero-filled
                                                  tensor

  Ones                    `torch.ones()`          Creates a one-filled
                                                  tensor

  Random values           `torch.rand()`          Creates uniform random
                                                  values

  Custom values           `torch.tensor()`        Creates a tensor from
                                                  supplied data

  Range                   `torch.arange()`        Creates values with a
                                                  step

  Even spacing            `torch.linspace()`      Creates evenly spaced
                                                  values

  Identity matrix         `torch.eye()`           Creates an identity
                                                  matrix

  Constant values         `torch.full()`          Fills a tensor with a
                                                  chosen value

  Shape                   `.shape`                Returns dimension sizes

  Number of dimensions    `.ndim`                 Returns the number of
                                                  axes

  Data type               `.dtype`                Returns the tensor's
                                                  data type

  Convert dtype/device    `.to()`                 Converts or moves a
                                                  tensor

  Same shape, zeros       `torch.zeros_like()`    Creates zeros matching
                                                  another tensor's shape

  Sum                     `torch.sum()`           Adds values

  Mean                    `torch.mean()`          Calculates the average

  Matrix multiplication   `torch.matmul()`        Multiplies matrices

  Transpose               `.T` /                  Swaps dimensions for a
                          `torch.transpose()`     2D transpose

  In-place addition       `.add_()`               Modifies the original
                                                  tensor

  Clone                   `torch.clone()`         Creates a separate copy

  Reshape                 `.reshape()`            Changes shape

  Flatten                 `.flatten()`            Converts to 1D

  Permute                 `.permute()`            Reorders dimensions

  Add dimension           `.unsqueeze()`          Adds a size-1 dimension

  Remove size-1 dimension `.squeeze()`            Removes dimensions of
                                                  size 1

  NumPy to tensor         `torch.from_numpy()`    Converts a NumPy array

  Tensor to NumPy         `.numpy()`              Converts a CPU tensor
                                                  to NumPy
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## 20. Important points to remember

1.  A tensor is a multidimensional data structure used throughout deep
    learning.
2.  The number of dimensions is not the same thing as the number of
    elements.
3.  `.shape` tells you the size of each axis; `.ndim` tells you how many
    axes exist.
4.  `torch.empty()` does not initialize values to zero.
5.  `torch.rand()` generates random values; `torch.manual_seed()` helps
    make the random sequence reproducible.
6.  `torch.zeros_like()` and other `_like` methods create tensors
    matching another tensor's shape.
7.  The `dtype` controls the type of values stored in a tensor.
8.  Scalar operations apply a scalar to tensor elements; element-wise
    operations combine corresponding elements.
9.  Reduction operations summarize values across a tensor or a
    dimension.
10. Matrix multiplication is different from element-wise multiplication.
11. In-place operations modify the original tensor.
12. Assignment creates another reference; cloning creates separate
    tensor data.
13. GPU acceleration can speed up suitable workloads.
14. `reshape()` changes shape, `permute()` changes dimension order,
    `unsqueeze()` adds a size-1 dimension, and `squeeze()` removes
    size-1 dimensions.
15. PyTorch tensors can interoperate with NumPy arrays.

------------------------------------------------------------------------
# PyTorch Dataset and DataLoader

**Source:** CampusX — *Dataset & DataLoader Class in PyTorch | Video 6*  
**Topic:** Deep Learning with PyTorch

## 1. Why do we need Dataset and DataLoader?

Suppose a dataset contains 1,000 samples. Full-batch gradient descent processes all 1,000 samples together for one parameter update. This can be memory-intensive.

Mini-batch gradient descent divides the dataset into smaller groups. For 1,000 samples and a batch size of 100, there are 10 batches. For each batch, the model performs a forward pass, calculates loss, computes gradients, and updates parameters.

A complete pass through the training dataset is called an **epoch**.

## 2. Limitations of manual batching

The source identifies four limitations:

1. **No standard interface for diverse data sources:** CSV files, image folders, databases, and other sources need different loading logic.
2. **Difficult on-the-fly transformations:** Resizing, normalization, augmentation, lowercasing, and tokenization need to be applied as samples are retrieved.
3. **Shuffling and sampling complexity:** Randomizing indices and implementing sampling strategies requires extra code.
4. **Lack of parallelization and batch management:** Sequential loading can make the GPU wait while the CPU prepares data.

## 3. Dataset and DataLoader architecture

PyTorch separates data access from batch delivery.

- **Raw data:** Arrays, CSV files, image folders, databases, or other sources.
- **Dataset:** Defines how to retrieve one sample by index.
- **DataLoader:** Wraps a Dataset and manages batching, shuffling, worker processes, collation, and memory pinning.
- **Training loop:** Receives mini-batches and passes them to the model.

Conceptual flow:

```text
Raw data
   |
   v
Dataset
   |  __getitem__(index)
   v
Individual samples
   |
   v
DataLoader
   |  sampler + batching + collate_fn
   v
Mini-batch (X_batch, y_batch)
   |
   v
Model training loop
   |
   v
Forward -> Loss -> Backward -> Optimizer update
```

## 4. Creating a custom Dataset

A custom Dataset inherits from `torch.utils.data.Dataset` and implements three methods.

| Method | Responsibility |
|---|---|
| `__init__()` | Stores data, paths, or loading configuration |
| `__len__()` | Returns the number of samples |
| `__getitem__(idx)` | Returns the sample at a given index |

```python
import torch
from torch.utils.data import Dataset

class CustomDataset(Dataset):
    def __init__(self, features, labels):
        self.features = features
        self.labels = labels

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        sample_x = self.features[idx]
        sample_y = self.labels[idx]
        # Optional transformations can be applied here.
        return sample_x, sample_y
```

`__getitem__()` normally returns a pair `(feature, label)` for supervised learning. It can also apply transformations before returning the sample.

## 5. Creating and iterating over a DataLoader

```python
from torch.utils.data import DataLoader

data_loader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True
)

for batch_x, batch_y in data_loader:
    # Use this mini-batch in the training loop.
    pass
```

The DataLoader is an iterable. Each iteration yields a batch, rather than one individual sample.

## 6. How DataLoader works

When a DataLoader is iterated over, the source describes these steps:

1. **Sampling:** A sampler produces dataset indices. With `shuffle=True`, the order is randomized.
2. **Batch chunking:** The indices are divided into groups according to `batch_size`.
3. **Sample retrieval:** The DataLoader requests each sample through `dataset[idx]`, which invokes `__getitem__()`.
4. **Collation:** The `collate_fn` combines the individual samples into a batch. The default collation stacks compatible tensors.

For example, if the sampled order is `[4, 6, 1, 3, 9, 0]` and the batch size is 2, the batches of indices are `[4, 6]`, `[1, 3]`, and `[9, 0]`.

## 7. Advanced DataLoader parameters

| Parameter | Purpose |
|---|---|
| `batch_size` | Number of samples in each batch |
| `shuffle` | Randomizes sample order |
| `num_workers` | Number of subprocesses used for data loading |
| `collate_fn` | Defines how individual samples are combined |
| `sampler` | Controls how indices are selected |
| `pin_memory` | Uses page-locked CPU memory to help speed CPU-to-GPU transfers |
| `drop_last` | Drops the final incomplete batch |

### `num_workers`

Using more than zero workers allows subprocesses to load and prepare data while the model works on another batch. The useful number depends on the data, hardware, and environment.

### Custom `collate_fn`

This is useful for variable-length data such as text or audio. For example:

```text
Sequence A: [10, 20]
Sequence B: [10, 20, 30, 40]

After padding:

Sequence A: [10, 20,  0,  0]
Sequence B: [10, 20, 30, 40]
```

A custom collation function can pad samples to a common length and combine them.

### Custom Sampler

A sampler controls which dataset indices are selected. The source mentions `WeightedRandomSampler` as a way to sample minority-class examples more often when classes are imbalanced.

### `pin_memory=True`

Pinned (page-locked) CPU memory can make host-to-device transfers faster when moving batches to a GPU.

### `drop_last=True`

If there are 103 samples and `batch_size=32`, there are three complete batches and one incomplete batch of seven samples. With `drop_last=True`, that final incomplete batch is discarded.

## 8. Hands-on synthetic-data example

The source demonstrates creating a small binary classification dataset with scikit-learn, converting it to tensors, and iterating over a DataLoader.

```python
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.datasets import make_classification

class CustomDataset(Dataset):
    def __init__(self, features, labels):
        self.features = features
        self.labels = labels

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

# Generate 10 samples with 2 features.
X_raw, y_raw = make_classification(
    n_samples=10,
    n_features=2,
    n_informative=2,
    n_redundant=0,
    random_state=42
)

# Convert NumPy arrays into PyTorch tensors.
X_tensor = torch.tensor(X_raw, dtype=torch.float32)
y_tensor = torch.tensor(y_raw, dtype=torch.float32)

# Create Dataset and DataLoader.
dataset = CustomDataset(X_tensor, y_tensor)
data_loader = DataLoader(dataset, batch_size=2, shuffle=True)

print("Dataset length:", len(dataset))
print("Sample at index 0:", dataset[0])

for batch_idx, (batch_x, batch_y) in enumerate(data_loader):
    print(f"Batch {batch_idx + 1}")
    print("X shape:", batch_x.shape)
    print("y shape:", batch_y.shape)
```

There are 10 samples and the batch size is 2, so the loader produces 5 batches. Each feature batch has shape `(2, 2)` and each label batch has shape `(2,)` in this example.

## 9. End-to-end Breast Cancer training pipeline

The source uses the scikit-learn Breast Cancer dataset for binary classification.

### Step 1: Load and split data

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

data = load_breast_cancer()
X, y = data.data, data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

### Step 2: Scale features

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

Fit the scaler on the training data, then use that fitted scaler to transform the test data.

### Step 3: Convert to tensors

```python
import torch

X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)

X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)
```

`unsqueeze(1)` adds a second dimension to the labels. For example, it changes a label tensor from shape `(N,)` to `(N, 1)`.

### Step 4: Define Dataset and DataLoader

```python
from torch.utils.data import Dataset, DataLoader

class CancerDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

train_dataset = CancerDataset(X_train_tensor, y_train_tensor)
test_dataset = CancerDataset(X_test_tensor, y_test_tensor)

train_loader = DataLoader(
    train_dataset, batch_size=32, shuffle=True
)
test_loader = DataLoader(
    test_dataset, batch_size=32, shuffle=False
)
```

Training data is shuffled in this example. Test data is not shuffled.

### Step 5: Define the model

```python
import torch.nn as nn

class BinaryClassifier(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.linear1 = nn.Linear(input_dim, 16)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(16, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.linear1(x)
        out = self.relu(out)
        out = self.linear2(out)
        return self.sigmoid(out)
```

The model maps the input features to 16 hidden units, applies ReLU, maps to one output, and applies sigmoid.

### Step 6: Define loss and optimizer

```python
import torch.optim as optim

model = BinaryClassifier(X_train.shape[1])
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
```

### Step 7: Train with mini-batches

```python
epochs = 20

for epoch in range(epochs):
    model.train()
    running_loss = 0.0

    for batch_X, batch_y in train_loader:
        optimizer.zero_grad()

        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * batch_X.size(0)

    epoch_loss = running_loss / len(train_dataset)

    if (epoch + 1) % 5 == 0:
        print(
            f"Epoch [{epoch+1}/{epochs}], "
            f"Training Loss: {epoch_loss:.4f}"
        )
```

The inner loop receives one mini-batch at a time. It clears old gradients, performs the forward pass, computes loss, backpropagates gradients, and updates the parameters.

The loss is multiplied by the batch size before accumulating so that the epoch loss is averaged over the number of training samples.

## 10. Dataset and DataLoader shape reference

For the Breast Cancer example in the source:

- Total samples: 569
- Training samples after an 80/20 split: 455
- Test samples: 114
- Input features: 30
- Training batch size: 32

| Tensor | Expected shape |
|---|---|
| `X_train_tensor` | `(455, 30)` |
| `y_train_tensor` | `(455, 1)` |
| `X_test_tensor` | `(114, 30)` |
| `y_test_tensor` | `(114, 1)` |
| A full training batch of X | `(32, 30)` |
| A full training batch of y | `(32, 1)` |

The final batch can be smaller than 32 because the number of training samples is not divisible by the batch size.

## 11. Quick revision

- `Dataset` defines how an individual sample is accessed.
- `__init__()` initializes the dataset.
- `__len__()` returns the number of samples.
- `__getitem__(idx)` retrieves one sample.
- `DataLoader` creates an iterable over batches.
- `batch_size` determines the number of samples in a batch.
- `shuffle=True` randomizes the order of training samples.
- `collate_fn` combines individual samples into a batch.
- `num_workers` enables subprocess-based loading.
- `sampler` controls index selection.
- `pin_memory` can improve CPU-to-GPU transfer.
- `drop_last` discards an incomplete final batch.

## 12. Source reference

CampusX, **Dataset & DataLoader Class in PyTorch | Video 6**. These notes follow the supplied transcript and its examples.

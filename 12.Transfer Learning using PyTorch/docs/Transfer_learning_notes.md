# Transfer Learning using PyTorch

## What is Transfer Learning?

**Definition:** Transfer Learning is a machine learning technique where
a model trained on one task is reused for a different but related task.

### Why is Transfer Learning useful?

The video identifies two fundamental disadvantages of Deep Learning:

1.  **Data hungry:** Deep Learning models generally need a large amount
    of data to achieve good performance.
2.  **Training is costly:** Training can require substantial
    computational resources, including GPUs, which may be expensive or
    unavailable.

Not everyone has access to a very large dataset or powerful hardware.
Transfer Learning helps by reusing a model that has already been trained
on a large dataset and adapting it to a smaller, related dataset.

### Basic idea

Instead of training a model from scratch: 1. Start with a model already
trained on a large dataset. 2. Reuse the knowledge it learned. 3. Adapt
the model to a smaller, related dataset.

## 3. Real-life analogy: bicycle to motorcycle

The instructor compares Transfer Learning to learning how to ride a
motorcycle.

-   **Person A** learned to ride a bicycle as a child.
-   **Person B** has never ridden a bicycle.
-   Both now want to learn to ride a motorcycle.

Person A already has some relevant knowledge: balance, focus, and
handling. That previous learning can help with the new but related
skill. Person B has to learn more of those fundamentals from scratch.

Similarly, a pretrained neural network has already learned useful
patterns. Those patterns can be reused for a related task.

##  The two-step Transfer Learning process

### Step 1: Pre-training

Train a model on a large dataset. The example in the video is
ImageNet: - Approximately **1.4 million images** - **1,000 classes**

### Step 2: Fine-tuning

Reuse the pretrained model and train it for a new, related task using a
smaller dataset.

In the video's example: - Original dataset: ImageNet - New dataset:
Fashion MNIST - Original classes: 1,000 - Target classes: 10

The model's previously learned knowledge is reused for the new
classification problem.

## Freezing and fine-tuning CNN layers

The video describes two stages:

-   **Pre-training:** The CNN is trained on a large dataset. Its
    convolutional, pooling, and fully connected parts learn from that
    dataset.
-   **Fine-tuning for the new task:** For the approach demonstrated, the
    initial convolutional feature-extraction layers are frozen, while
    the final classifier is retrained for the new dataset.

### What different CNN layers learn

  -----------------------------------------------------------------------
  CNN part                Features described in   Examples
                          the video               
  ----------------------- ----------------------- -----------------------
  Early convolutional     Edges                   Vertical, horizontal,
  layers                                          and slanted edges

  Middle convolutional    Shapes                  Triangles, squares, and
  layers                                          circles

  Late convolutional /    More complex object     Cats, dogs, T-shirts
  fully connected layers  features                
  -----------------------------------------------------------------------

### Why freeze early and middle layers?

The instructor's explanation is that basic edges and shapes are
reusable: images of different objects are built from visual patterns
such as edges and shapes. Therefore, the early and middle layers can
provide useful general features for a new image dataset.

**Freezing** means the selected parameters are not updated during
training. In the implementation in this video, the feature extractor is
frozen and the new classifier is trained.

> The video explains this as a common Transfer Learning strategy. Its
> actual code freezes `vgg16.features` and replaces and trains the
> classifier.

##  VGG16 architecture

The model used in the video is **VGG16**, a well-known pretrained
computer-vision model.

According to the transcript, the VGG16 model used was trained on
ImageNet, which has approximately 1.4 million images and 1,000 classes.

The architecture is described in two main parts:

1.  **Feature extractor:** Convolutional and pooling layers. These
    extract image features.
2.  **Classifier:** Fully connected layers. These use extracted features
    to produce class predictions.

### Five-step workflow used in the video

1.  Import the pretrained VGG16 model from `torchvision`.
2.  Remove or replace its original classifier, which predicts 1,000
    ImageNet classes.
3.  Attach a custom classifier for the 10 Fashion MNIST classes.
4.  Freeze the feature extractor parameters using
    `requires_grad = False`.
5.  Train the model on Fashion MNIST.

##  Fashion MNIST data preparation

### The input-shape mismatch

The video identifies a mismatch between the pretrained VGG16 model's
expected input and Fashion MNIST:

  Property                  VGG16 / ImageNet input described in video   Fashion MNIST
  ------------------------- ------------------------------------------- -----------------------------
  Channels                  3-channel RGB                               1-channel grayscale
  Image size                224 × 224                                   28 × 28
  Original representation   Image                                       Flattened row of 784 values

The Fashion MNIST examples therefore need to be reshaped and transformed
before they are passed to VGG16.

### Transformation workflow

The transcript describes these preparation steps:

1.  Reshape the 784-value one-dimensional row into a `28 × 28` image.
2.  Convert the image dtype to `np.uint8`.
3.  Repeat the grayscale image across three channels to create a
    3-channel image (`3 × 28 × 28` in channel-first notation; the NumPy
    stack in the code creates channel-last layout).
4.  Convert the array to a PIL image using `transforms.ToPILImage()`.
5.  Resize the image to `256 × 256`.
6.  Apply a center crop to obtain `224 × 224`.
7.  Apply `ToTensor()` to convert the image to a PyTorch tensor and
    scale pixel values to `[0, 1]`.
8.  Normalize using the ImageNet channel means and standard deviations:
    -   Mean: `[0.485, 0.456, 0.406]`
    -   Standard deviation: `[0.229, 0.224, 0.225]`

### Transformation pipeline

``` python
from torchvision import transforms

custom_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])
```

`transforms.Compose()` chains the transformations so they are applied in
sequence.

##  PyTorch implementation from the video

###  Imports

``` python
import torch
import torch.nn as nn
from torchvision import transforms, models
import numpy as np
```

-   `torch`: PyTorch tensor and model functionality.
-   `torch.nn`: Neural-network layers and loss functions.
-   `torchvision.transforms`: Image transformations.
-   `torchvision.models`: Pretrained model architectures such as VGG16.
-   `numpy`: Array reshaping and dtype conversion.

###  Custom Dataset class

The transcript presents the following dataset logic:

``` python
class CustomDataset:
    def __init__(self, features, labels, transform=None):
        self.features = features
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        # Step 1: reshape to 28x28
        img = self.features[idx].reshape(28, 28)

        # Step 2: convert dtype to uint8
        img = img.astype(np.uint8)

        # Step 3: repeat 3 channels for RGB
        img = np.stack([img] * 3, axis=-1)

        # Step 4: convert to PIL Image
        img = transforms.ToPILImage()(img)

        # Step 5: apply custom transforms
        if self.transform:
            img = self.transform(img)

        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return img, label
```

**What the methods do:** - `__init__`: Stores the features, labels, and
optional transformation. - `__len__`: Returns the number of samples. -
`__getitem__`: Retrieves one sample, reshapes and converts its image,
applies transformations, converts its label to `torch.long`, and returns
`(image, label)`.

**Important source-code note:** The transcript writes
`class CustomDataset:` without showing inheritance from
`torch.utils.data.Dataset`. The methods shown express the intended
dataset behavior; the transcript's snippet should be kept distinct from
any additional implementation changes.

###  Load VGG16 and freeze the feature extractor

``` python
# Import pretrained VGG16
vgg16 = models.vgg16(pretrained=True)

# Freeze feature extractor parameters
for param in vgg16.features.parameters():
    param.requires_grad = False
```

-   `models.vgg16(pretrained=True)` loads the pretrained VGG16 model in
    the style used in the video.
-   `vgg16.features` refers to the feature-extraction part of the model.
-   `param.requires_grad = False` prevents gradients from being
    calculated for those feature-extractor parameters during training.

###  Replace the original classifier

The original classifier is designed for the 1,000 ImageNet classes. The
video replaces it with a classifier that outputs 10 Fashion MNIST
classes.

``` python
vgg16.classifier = nn.Sequential(
    nn.Linear(25088, 1024),
    nn.ReLU(),
    nn.Dropout(0.5),

    nn.Linear(1024, 512),
    nn.ReLU(),
    nn.Dropout(0.5),

    nn.Linear(512, 10)
)

vgg16 = vgg16.to(device)
```

The new classifier contains: - Linear layer: `25088 → 1024` - ReLU
activation - Dropout with probability `0.5` - Linear layer:
`1024 → 512` - ReLU activation - Dropout with probability `0.5` - Final
linear layer: `512 → 10`

The final layer has 10 outputs because Fashion MNIST has 10 target
classes.

###  Optimizer and training setup

``` python
# Train only classifier parameters
optimizer = torch.optim.Adam(
    vgg16.classifier.parameters(),
    lr=0.0001
)

criterion = nn.CrossEntropyLoss()
epochs = 10
```

-   **Optimizer:** Adam.
-   **Learning rate:** `0.0001`.
-   **Loss function:** `CrossEntropyLoss`.
-   **Epochs:** `10`.
-   The optimizer receives only `vgg16.classifier.parameters()`,
    matching the decision to train the new classifier while keeping the
    feature extractor frozen.

##  Training, evaluation, and results

### GPU resource limitation

The instructor reports that VGG16 requires significant GPU computation.
While training on Google Colab, the available free-tier GPU compute
units were exhausted around **Epoch 6**.

This illustrates that using a pretrained model can reduce the need to
learn all features from scratch, but a large model can still require
substantial compute resources.

### Evaluation

The transcript says to put the model in evaluation mode before
evaluating it on the test loader:

``` python
vgg16.eval()
```


##  Key takeaways

1.  Transfer Learning reuses knowledge from a model trained on a
    different but related task.
2.  Pre-training is performed on a large dataset; fine-tuning adapts the
    model to a new task.
3.  CNN layers learn features at different levels, from edges to shapes
    to complex objects.
4.  Freezing selected layers prevents their parameters from being
    updated.
5.  VGG16 is divided into a feature extractor and a classifier.
6.  The original 1,000-class classifier is replaced with a 10-class
    classifier for Fashion MNIST.
7.  Fashion MNIST images need reshaping, three-channel conversion,
    resizing, cropping, tensor conversion, and normalization for the
    input preparation described in the video.
8.  The demonstrated setup freezes the feature extractor and trains the
    new classifier.
9.  The instructor reports approximately 94%+ accuracy with VGG16
    Transfer Learning.
10. Large pretrained models can still require significant GPU resources.

------------------------------------------------------------------------

## Quick revision

  -----------------------------------------------------------------------
  Term                                Meaning in this video
  ----------------------------------- -----------------------------------
  Transfer Learning                   Reusing a model's learned knowledge
                                      for a related task

  Pre-training                        Training on a large dataset such as
                                      ImageNet

  Fine-tuning                         Adapting the pretrained model to a
                                      new dataset

  Feature extractor                   CNN layers that extract image
                                      features

  Classifier                          Layers that map extracted features
                                      to class predictions

  Freezing                            Preventing selected parameters from
                                      being updated

  VGG16                               The pretrained CNN architecture
                                      used in the demonstration

  `requires_grad = False`             Disables gradient tracking for the
                                      selected parameters

  `ToPILImage()`                      Converts an array/tensor image into
                                      a PIL image

  `CenterCrop(224)`                   Crops the center to 224 × 224

  `Normalize()`                       Normalizes tensor channels using
                                      the specified mean and standard
                                      deviation

  `CrossEntropyLoss`                  Loss function selected for the
                                      10-class classification task
  -----------------------------------------------------------------------

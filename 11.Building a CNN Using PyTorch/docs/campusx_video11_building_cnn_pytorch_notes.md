# Building a CNN Using PyTorch --- CampusX Video 11

##  Recap: The Previous ANN Versions

The instructor reviews the progress made on Fashion-MNIST using ANN
models.

  ------------------------------------------------------------------------
  ANN version           What changed                       Reported result
  --------------------- --------------------- ----------------------------
  Version 1             Trained on a subset         About **83% accuracy**
                        of the dataset        
                        because CPU training  
                        was slow              

  Version 2             Used the GPU, making            About **88.9% test
                        it possible to train                    accuracy**
                        on the complete       
                        dataset               

  Version 3             Added Batch                     About **88.9% test
                        Normalization,          accuracy** and about **93%
                        Dropout, and weight            training accuracy**
                        decay to control      
                        overfitting           

  Version 4             Used Optuna with            About **90% accuracy**
                        Bayesian optimization 
                        for hyperparameter    
                        tuning                
  ------------------------------------------------------------------------

### The overfitting issue

In ANN Version 2:

-   Training accuracy was around **98%**.
-   Test accuracy was around **88.9%**.

The large gap indicated that the model was overfitting: it performed
very well on training data but less well on unseen test data.

Version 3 tried to control this using:

-   Batch Normalization
-   Dropout
-   Weight decay

These techniques reduced training accuracy to around 93%, while test
accuracy stayed around 88.9%. The instructor describes this as gaining
some control over overfitting.

Version 4 then used Optuna for hyperparameter tuning and reached
approximately 90% accuracy.

------------------------------------------------------------------------

##  Why Move from ANN to CNN?

The best tuned ANN reached approximately **90% accuracy**, but the
instructor explains that ordinary ANN architectures have limitations
when working with image-based data.

A CNN is designed to work especially well with **grid-based data**, such
as images and video frames.

### Grid-based data

An image can be represented as a grid of pixel values:

-   Every pixel has a numerical value.
-   These values can be arranged in rows and columns.
-   A video contains multiple frames, and each frame is an image.

CNNs can identify spatial patterns in this kind of data.

### Applications mentioned

The video identifies these computer-vision tasks as examples:

-   Image classification
-   Image recognition
-   Object detection

The expectation in this project is that using a CNN on Fashion-MNIST
will produce better results than the ANN.

------------------------------------------------------------------------

##  High-Level CNN Architecture

The instructor divides a CNN into two major stages.

### Stage 1: Feature Extraction

The first stage extracts useful features from images. The video
describes two main operations:

1.  **Convolutional layer**
    -   Uses small filters, such as a 3 × 3 filter.
    -   Applies these filters to the image.
    -   Aims to extract low-level features, such as edges.
2.  **Pooling layer**
    -   Reduces the spatial size of the image or feature tensor.

For an intuitive example, in a cat-versus-dog task, useful features
might include pointed ears, tails, or whiskers. The feature-extraction
stage learns patterns that can help distinguish image categories.

### Stage 2: Classification

After feature extraction:

1.  The resulting tensor is flattened into a one-dimensional
    representation.
2.  It is passed to a fully connected neural network.
3.  Dense/linear layers process the extracted features.
4.  The output layer produces class scores or class probabilities, as
    described in the video.

**Overall flow:**

``` text
Input Image
    ↓
Convolution
    ↓
Pooling
    ↓
Convolution
    ↓
Pooling
    ↓
Flatten
    ↓
Fully Connected Layers
    ↓
Output Classes
```

------------------------------------------------------------------------

## Fashion-MNIST CNN: Input Details

The input shape used in the video is:

``` text
(1, 28, 28)
```

This means:

  Dimension   Meaning
  ----------- -------------------------
  `1`         One channel: grayscale
  `28`        Image height: 28 pixels
  `28`        Image width: 28 pixels

The original flattened representation has 784 values. For a CNN, the
data is reshaped into the image format `(1, 28, 28)` for each image. A
batch of images also has a leading batch dimension.

For example, a batch of 32 images has the shape:

``` text
(32, 1, 28, 28)
```

------------------------------------------------------------------------

##  CNN Architecture Used in the Video

The model has two main parts:

1.  `features`: convolutional feature extraction
2.  `classifier`: fully connected classification

### 6.1 Feature Extraction Stage

There are two Conv + Pool pairs.

#### Pair 1

  -----------------------------------------------------------------------
  Layer                   Configuration           Output shape (per
                                                  image)
  ----------------------- ----------------------- -----------------------
  Input                   1 channel, 28 × 28      `(1, 28, 28)`

  Conv2D                  1 input channel, 32     `(32, 28, 28)`
                          output channels, 3 × 3  
                          kernel, padding 1       

  BatchNorm2d             32 channels             `(32, 28, 28)`

  ReLU                    Activation              `(32, 28, 28)`

  MaxPool2d               2 × 2 kernel, stride 2  `(32, 14, 14)`
  -----------------------------------------------------------------------

The convolution uses `padding=1`, which preserves the spatial height and
width for this 3 × 3 convolution. Max pooling then reduces 28 × 28 to 14
× 14.

#### Pair 2

  -----------------------------------------------------------------------
  Layer                   Configuration           Output shape (per
                                                  image)
  ----------------------- ----------------------- -----------------------
  Input to pair           32 channels, 14 × 14    `(32, 14, 14)`

  Conv2D                  32 input channels, 64   `(64, 14, 14)`
                          output channels, 3 × 3  
                          kernel, padding 1       

  BatchNorm2d             64 channels             `(64, 14, 14)`

  ReLU                    Activation              `(64, 14, 14)`

  MaxPool2d               2 × 2 kernel, stride 2  `(64, 7, 7)`
  -----------------------------------------------------------------------

The second convolution preserves 14 × 14 spatial dimensions, and the
second pooling operation reduces them to 7 × 7.

### Feature extraction shape progression

``` text
(1, 28, 28)
      │
      ▼
Conv2D: 32 filters, 3×3, padding=1
      │
      ▼
(32, 28, 28)
      │
      ▼
BatchNorm2d → ReLU
      │
      ▼
MaxPool2d: 2×2, stride=2
      │
      ▼
(32, 14, 14)
      │
      ▼
Conv2D: 64 filters, 3×3, padding=1
      │
      ▼
(64, 14, 14)
      │
      ▼
BatchNorm2d → ReLU
      │
      ▼
MaxPool2d: 2×2, stride=2
      │
      ▼
(64, 7, 7)
```

### Classification Stage

After feature extraction, the tensor has shape:

``` text
(64, 7, 7)
```

The classifier performs these operations:

  Layer     Configuration                           Output features
  --------- ------------------------------------- -----------------
  Flatten   Converts `64 × 7 × 7` into a vector                3136
  Linear    `3136 → 128`                                        128
  ReLU      Activation                                          128
  Dropout   `p=0.5`                                             128
  Linear    `128 → 64`                                           64
  ReLU      Activation                                           64
  Dropout   `p=0.5`                                              64
  Linear    `64 → 10`                                            10

The flatten size is:

\[ 64 `\times 7`{=tex} `\times 7`{=tex} = 3136 \]

The final layer has 10 output units because the Fashion-MNIST task in
the video has 10 classes.

------------------------------------------------------------------------

## 7. Complete PyTorch Model Code

The transcript gives the following model structure:

``` python
import torch
import torch.nn as nn


class FashionCNN(nn.Module):

    def __init__(self, in_channels=1):
        super().__init__()

        # Feature extraction stage
        self.features = nn.Sequential(
            nn.Conv2d(
                in_channels,
                32,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(
                32,
                64,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        # Classification stage
        self.classifier = nn.Sequential(
            nn.Flatten(),

            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(64, 10)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
```

### Understanding the code structure

#### `class FashionCNN(nn.Module)`

The model is defined as a custom PyTorch neural network by inheriting
from `nn.Module`.

#### `super().__init__()`

Initializes the parent `nn.Module` class so that PyTorch can manage the
model's layers and parameters.

#### `self.features = nn.Sequential(...)`

Groups the feature-extraction layers into one sequential block. The
layers are applied in the order in which they are written.

#### `nn.Conv2d(...)`

Defines a two-dimensional convolutional layer.

In the first convolution:

``` python
nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
```

-   `in_channels`: number of channels in the input image.
-   `32`: number of output channels/filters.
-   `kernel_size=3`: a 3 × 3 kernel.
-   `padding=1`: padding around the input so that this convolution
    preserves the spatial size.

#### `nn.BatchNorm2d(32)` and `nn.BatchNorm2d(64)`

Apply batch normalization to the corresponding feature channels, as used
in the architecture presented in the video.

#### `nn.ReLU()`

Applies the ReLU activation function.

#### `nn.MaxPool2d(2, 2)`

Uses a 2 × 2 pooling window with stride 2 to reduce the spatial
dimensions by half in this architecture.

#### `self.classifier = nn.Sequential(...)`

Groups the flattening and fully connected classification layers.

#### `nn.Flatten()`

Converts the feature tensor into a vector for the linear layers.

#### `nn.Linear(...)`

Defines fully connected layers:

-   `3136 → 128`
-   `128 → 64`
-   `64 → 10`

#### `nn.Dropout(0.5)`

Uses dropout with probability 0.5 in the two hidden-layer sections of
the classifier.

#### `forward(self, x)`

Defines the forward pass:

1.  Pass the input through the feature-extraction block.
2.  Pass the resulting features through the classifier.
3.  Return the output.

------------------------------------------------------------------------

## 8. Training Configuration

The video reports the following training settings:

  Hyperparameter      Value
  ---------------- --------
  Learning rate      `0.01`
  Batch size           `32`
  Epochs              `100`

The transcript says the instructor modifies the earlier ANN project code
rather than writing the complete project from scratch.

### Data reshaping

The images are reshaped from 784 columns into the CNN image shape:

``` text
(1, 28, 28)
```

The batch dimension is added by the data-loading process, giving batches
a shape such as:

``` text
(batch_size, 1, 28, 28)
```

------------------------------------------------------------------------

##  Results

After training, the video reports:

  Metric                        Reported result
  --------------------------- -----------------
  CNN test accuracy                   **92.6%**
  CNN training accuracy               **99.9%**
  Best earlier ANN accuracy       About **90%**

### Comparison: ANN vs CNN

  Model                Reported accuracy
  ---------------- ---------------------
  Best tuned ANN               About 90%
  Basic CNN          92.6% test accuracy

The basic CNN surpassed the best hyperparameter-tuned ANN in test
accuracy.

### Overfitting observation

The CNN's training accuracy was 99.9%, while its test accuracy was
92.6%.

This difference indicates that the CNN was also showing some
overfitting. The instructor attributes this in the transcript to the
dataset size and the lack of heavy data augmentation.
------------------------------------------------------------------------


##  Key Takeaways

1.  CNNs are neural networks particularly suited to grid-based data such
    as images.
2.  The video presents a CNN as two main stages: feature extraction and
    classification.
3.  Convolutional layers extract features, while pooling layers reduce
    spatial dimensions.
4.  The extracted feature tensor is flattened before being passed to
    fully connected layers.
5.  The Fashion-MNIST images use one grayscale channel and dimensions of
    28 × 28.
6.  The CNN uses two convolution-and-pooling pairs.
7.  The feature tensor changes from `(1, 28, 28)` to `(32, 14, 14)` and
    then `(64, 7, 7)`.
8.  Flattening produces 3136 features.
9.  The classifier uses hidden layers of 128 and 64 units, followed by
    an output layer of 10 units.
10. The model achieves a reported test accuracy of 92.6%, higher than
    the earlier ANN's approximately 90%.
11. The reported 99.9% training accuracy versus 92.6% test accuracy
    indicates some overfitting.
12. The next planned steps are CNN optimization, Optuna tuning, and
    transfer learning.

------------------------------------------------------------------------

## 12. Important Numbers to Remember

  Item                                            Value
  ------------------------------------ ----------------
  Input image size                            `28 × 28`
  Input channels                                    `1`
  First convolution output channels                `32`
  Second convolution output channels               `64`
  Convolution kernel size                       `3 × 3`
  Convolution padding                               `1`
  Pooling kernel                                `2 × 2`
  Pooling stride                                    `2`
  Feature map after first pool           `32 × 14 × 14`
  Feature map after second pool            `64 × 7 × 7`
  Flattened features                             `3136`
  First hidden layer                        `128` units
  Second hidden layer                        `64` units
  Output units                                     `10`
  Dropout probability                             `0.5`
  Learning rate                                  `0.01`
  Batch size                                       `32`
  Epochs                                          `100`
  Test accuracy                                 `92.6%`
  Training accuracy                             `99.9%`

------------------------------------------------------------------------
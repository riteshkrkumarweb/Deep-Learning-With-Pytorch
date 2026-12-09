# Optimizing a Neural Network in PyTorch

## 1. What This Video Covers

This video focuses on reducing **overfitting** in a neural network
trained on the Fashion-MNIST dataset.

The instructor applies three techniques:

1.  L2 Regularization (Weight Decay)
2.  Dropout
3.  Batch Normalization

The model is trained again after applying these techniques, and its
training and test accuracy are compared.

------------------------------------------------------------------------

## 2. Problem Setup: Fashion-MNIST

Fashion-MNIST is an image dataset similar to MNIST, but instead of
handwritten digits, it contains images of clothing and apparel, such as:

-   T-shirts
-   Shoes
-   Women's clothing
-   Jackets

It is a **multiclass classification** problem with 10 classes.

### Progress before this video

The transcript describes two earlier stages:

  ------------------------------------------------------------------------
  Stage                 Training setup                   Reported accuracy
  --------------------- --------------------- ----------------------------
  Stage 1               CPU training using           Approximately 82--83%
                        5,000 images out of   
                        60,000                

  Stage 2               GPU training using         Test accuracy above 88%
                        all 60,000 images     
  ------------------------------------------------------------------------

Using the GPU made training faster, allowing the instructor to train on
the full dataset.

------------------------------------------------------------------------

## 3. Identifying the Overfitting Problem

The instructor evaluates the trained model on both the test data and the
training data.

  Dataset                 Accuracy before optimization
  --------------- ------------------------------------
  Training data                                    98%
  Test data                                      88.7%
  Gap               Approximately 10 percentage points

### What does this indicate?

The model performs very well on the training data but noticeably worse
on unseen test data.

This is **overfitting**.

In other words:

-   The model has learned the training examples very well.
-   It does not perform equally well on unseen examples.
-   Its ability to generalize is weaker than its training accuracy
    suggests.

### Goal of optimization

The goal is to reduce the gap between training accuracy and test
accuracy.

A smaller gap is evidence that the model is overfitting less. However,
the test accuracy must also remain useful; reducing training accuracy
alone is not the objective.

------------------------------------------------------------------------

## 4. Seven Ways to Reduce Overfitting

The instructor discusses seven possible approaches.

  --------------------------------------------------------------------------
                    No. Technique        Explanation        Used in this
                                                            video?
  --------------------- ---------------- ------------------ ----------------
                      1 Add more data    More training      No
                                         examples can       
                                         reduce the chance  
                                         of overfitting.    

                      2 Reduce network   Use fewer hidden   No
                        complexity       layers or neurons  
                                         when the           
                                         architecture is    
                                         too complex.       

                      3 Regularization   Add a penalty term Yes --- L2
                                         to the loss        
                                         objective.         

                      4 Dropout          Randomly turn off  Yes
                                         some neurons       
                                         during training.   

                      5 Data             Create modified    No
                        augmentation     versions of        
                                         training images    
                                         using              
                                         transformations.   

                      6 Batch            Normalize          Yes
                        Normalization    activations within 
                                         mini-batches; the  
                                         instructor also    
                                         describes a        
                                         regularization     
                                         side effect.       

                      7 Early Stopping   Stop training when No
                                         improvement in     
                                         loss stops.        
  --------------------------------------------------------------------------

### Why are some techniques not used here?

-   **More data:** The instructor already uses all 60,000 available
    images.
-   **Simpler architecture:** The model is already relatively simple,
    with two hidden layers.
-   **Data augmentation:** The instructor says it generally works better
    with CNN architectures and does not use it for this ANN example.
-   **Early stopping:** It is mentioned but not implemented in this
    video.

The three techniques selected are L2 Regularization, Dropout, and Batch
Normalization.

------------------------------------------------------------------------

## 5. Neural Network Architecture

The network used in the video has the following architecture:

``` text
Input Layer: 784 neurons
        |
        v
Hidden Layer 1: 128 neurons
        |
        v
Hidden Layer 2: 64 neurons
        |
        v
Output Layer: 10 neurons
```

  Layer              Number of neurons Purpose
  ---------------- ------------------- ---------------------------------
  Input                            784 Receives flattened image values
  Hidden layer 1                   128 Learns intermediate patterns
  Hidden layer 2                    64 Learns further representations
  Output                            10 Produces outputs for 10 classes

The network is fully connected.

------------------------------------------------------------------------

## 6. Technique 1: Dropout

### 6.1 Meaning

Dropout is a regularization technique in which randomly selected neurons
are turned off during training.

When a neuron is turned off:

-   Its incoming connections do not contribute.
-   Its outgoing connections do not contribute.
-   The network temporarily operates with fewer active neurons.

### 6.2 Why use Dropout?

The instructor explains two effects:

1.  The network temporarily becomes simpler during a training pass.
2.  This introduces a regularization effect that can reduce overfitting.

### 6.3 Dropout probability (`p`)

The `p` parameter specifies the probability of dropping a neuron.

Examples:

    Dropout value Meaning
  --------------- -------------------------
          `p=0.3` 30% dropout probability
          `p=0.5` 50% dropout probability

The instructor uses `p=0.3` in both hidden layers.

### 6.4 PyTorch implementation

``` python
# Hidden layer 1
self.fc1 = nn.Linear(784, 128)
self.relu1 = nn.ReLU()
self.dropout1 = nn.Dropout(p=0.3)

# Hidden layer 2
self.fc2 = nn.Linear(128, 64)
self.relu2 = nn.ReLU()
self.dropout2 = nn.Dropout(p=0.3)
```

### 6.5 Where should Dropout be applied?

According to the video:

-   Apply Dropout to hidden layers.
-   Apply it after the activation function.
-   Do not use Dropout during evaluation.

The intended hidden-layer sequence is:

``` text
Linear Layer
     |
     v
Activation (ReLU)
     |
     v
Dropout
```

### 6.6 Training mode vs. evaluation mode

  Mode         Dropout behavior
  ------------ ------------------------
  Training     Randomly drops neurons
  Evaluation   Dropout is inactive

In PyTorch, `model.eval()` switches the model into evaluation mode. It
disables Dropout behavior.

------------------------------------------------------------------------

## 7. Technique 2: Batch Normalization

### 7.1 Meaning

Batch Normalization normalizes activations using statistics calculated
from a mini-batch.

The instructor introduces it as a technique for improving training
stability.

### 7.2 The problem it addresses

A neural network passes the output of one layer to the next layer.

During training, the weights keep changing. As a result, the
distribution of values received by later layers can also keep changing.

The instructor describes this problem as **Internal Covariate Shift**.

This changing distribution can make training less stable.

### 7.3 How Batch Normalization works

For each mini-batch, Batch Normalization:

1.  Calculates the mini-batch mean.
2.  Calculates the mini-batch variance.
3.  Normalizes the activations using these statistics.
4.  Applies learnable scaling and shifting parameters.

The learnable parameters are:

-   **Gamma (γ):** Scaling parameter.
-   **Beta (β):** Shifting parameter.

### 7.4 Where should Batch Normalization be applied?

The order described in the video is:

``` text
Linear Layer
     |
     v
Batch Normalization
     |
     v
Activation (ReLU)
     |
     v
Dropout
```

Important points from the transcript:

-   It is typically applied to hidden layers.
-   It is placed after the linear layer.
-   It is placed before the activation function.
-   The example uses `nn.BatchNorm1d`.
-   The number passed to `BatchNorm1d` is the number of activations in
    that layer.

### 7.5 PyTorch implementation

``` python
# Hidden layer 1
self.fc1 = nn.Linear(784, 128)
self.bn1 = nn.BatchNorm1d(128)
self.relu1 = nn.ReLU()
self.dropout1 = nn.Dropout(p=0.3)

# Hidden layer 2
self.fc2 = nn.Linear(128, 64)
self.bn2 = nn.BatchNorm1d(64)
self.relu2 = nn.ReLU()
self.dropout2 = nn.Dropout(p=0.3)
```

### 7.6 Benefits described in the video

The instructor lists these effects:

1.  Improves training stability.
2.  Helps address the changing activation distributions discussed in the
    video.
3.  Can allow higher learning rates.
4.  Can make training faster.
5.  Has a regularization side effect because mini-batches can have
    different means and standard deviations.

### 7.7 Training mode vs. evaluation mode

  -----------------------------------------------------------------------
  Mode                                Batch Normalization behavior
  ----------------------------------- -----------------------------------
  Training                            Uses the current mini-batch
                                      statistics and updates running
                                      statistics

  Evaluation                          Uses the running statistics
                                      collected during training
  -----------------------------------------------------------------------

The transcript emphasizes that batch statistics are not recalculated in
the same way during evaluation.

------------------------------------------------------------------------

## 8. Technique 3: L2 Regularization

### 8.1 Meaning

L2 Regularization adds a penalty based on the squared values of the
model's weights to the original loss objective.

The transcript gives the following expression:

\[ Loss\_{total} = Loss\_{original} + `\lambda `{=tex}`\sum `{=tex}w\^2
\]

Where:

-   `Loss_original` is the original loss.
-   `w` represents model weights.
-   `Σw²` is the sum of squared weights.
-   `λ` (lambda) is the regularization coefficient.

### 8.2 Why use L2 Regularization?

Without the penalty, the model focuses on minimizing the original loss.

With L2 Regularization, the model must minimize:

1.  The original loss.
2.  The weight penalty.

This discourages very large weight values and can reduce overfitting.

### 8.3 Important points

-   The video describes L2 Regularization as being applied to weights,
    not biases.
-   A larger lambda means a stronger regularization penalty.
-   A smaller lambda means a weaker penalty.
-   The regularization penalty affects training.
-   The transcript says it does not affect evaluation or inference.

### 8.4 PyTorch implementation using `weight_decay`

The instructor applies L2 Regularization through the optimizer:

``` python
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001,
    weight_decay=1e-4
)
```

### Explanation

  -----------------------------------------------------------------------
  Parameter                           Meaning
  ----------------------------------- -----------------------------------
  `model.parameters()`                The model parameters given to the
                                      optimizer

  `lr=0.001`                          Learning rate

  `weight_decay=1e-4`                 Weight decay coefficient used for
                                      regularization
  -----------------------------------------------------------------------

`1e-4` is scientific notation for:

\[ 10\^{-4} = 0.0001 \]

------------------------------------------------------------------------

## 9. Applying All Three Techniques Together

The instructor combines all three techniques:

  Technique             PyTorch component or setting
  --------------------- ------------------------------------------------
  Dropout               `nn.Dropout(p=0.3)`
  Batch Normalization   `nn.BatchNorm1d(128)` and `nn.BatchNorm1d(64)`
  L2 Regularization     `weight_decay=1e-4` in the optimizer

### Hidden layer structure

``` text
Input
  |
  v
Linear(784, 128)
  |
  v
BatchNorm1d(128)
  |
  v
ReLU
  |
  v
Dropout(p=0.3)
  |
  v
Linear(128, 64)
  |
  v
BatchNorm1d(64)
  |
  v
ReLU
  |
  v
Dropout(p=0.3)
  |
  v
Output Layer(64, 10)
```

The transcript specifies that the output layer does not receive Batch
Normalization or Dropout in this implementation.

------------------------------------------------------------------------

## 10. Evaluation: Before vs. After Optimization

After applying the three techniques, the instructor trains the network
again for 100 epochs.

### Results

  -----------------------------------------------------------------------
  Metric                    Before optimization        After optimization
  ------------------- ------------------------- -------------------------
  Training accuracy                         98%                     93.2%

  Test accuracy                           88.7%                     88.3%

  Accuracy gap               Approximately 10.0         Approximately 4.9
                              percentage points         percentage points
  -----------------------------------------------------------------------

### What changed?

-   Training accuracy decreased from 98% to 93.2%.
-   Test accuracy changed from 88.7% to 88.3%.
-   The training--test gap decreased from approximately 10 percentage
    points to approximately 5 percentage points.

### Conclusion

The optimized model has a smaller training--test accuracy gap.

The instructor considers this a successful reduction in overfitting.

**Important:** The test accuracy did not increase in this experiment.
The improvement shown in the video is primarily the reduction in the gap
between training and test accuracy.

------------------------------------------------------------------------

## 11. Important PyTorch Mode: `model.eval()`

The instructor emphasizes setting the model to evaluation mode before
evaluating it.

``` python
model.eval()
```

This changes the behavior of certain layers:

  -----------------------------------------------------------------------
  Layer                   During training         During evaluation
  ----------------------- ----------------------- -----------------------
  Dropout                 Active                  Inactive

  Batch Normalization     Uses mini-batch         Uses running statistics
                          statistics              
  -----------------------------------------------------------------------

For evaluation, the model should be in evaluation mode so these layers
behave appropriately.

------------------------------------------------------------------------

## 12. Key Takeaways

1.  A large gap between training and test accuracy can indicate
    overfitting.
2.  More training data can help reduce overfitting.
3.  Reducing model complexity is another possible approach.
4.  Dropout randomly turns off neurons during training.
5.  Dropout is applied after the activation function in the example.
6.  Batch Normalization is applied after the linear layer and before the
    activation function.
7.  Batch Normalization uses learnable gamma and beta parameters.
8.  L2 Regularization penalizes large weights.
9.  PyTorch allows the instructor to apply weight decay through the
    optimizer.
10. `model.eval()` disables Dropout and makes Batch Normalization use
    its running statistics.
11. In the video, the training--test accuracy gap decreases from
    approximately 10 to approximately 5 percentage points.

------------------------------------------------------------------------

## 13. Important Code Snippets: Quick Revision

### Dropout

``` python
self.dropout1 = nn.Dropout(p=0.3)
self.dropout2 = nn.Dropout(p=0.3)
```

### Batch Normalization

``` python
self.bn1 = nn.BatchNorm1d(128)
self.bn2 = nn.BatchNorm1d(64)
```

### L2 Regularization / Weight Decay

``` python
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001,
    weight_decay=1e-4
)
```

### Evaluation mode

``` python
model.eval()
```

------------------------------------------------------------------------


#  RNN using PyTorch


##  What is an RNN?

A **Recurrent Neural Network (RNN)** is a neural network designed for
sequential data.

Traditional feedforward networks process information in one direction.
RNNs use recurrent connections: information from a previous step is
passed forward to a later step. This gives the network a mechanism for
carrying information about earlier inputs.

For text, this matters because the order and context of words can affect
meaning.

### Traditional ANN vs RNN

  -----------------------------------------------------------------------
  Traditional ANN                     RNN
  ----------------------------------- -----------------------------------
  Information flows from input        Uses recurrent connections between
  towards output.                     time steps.

  Inputs are processed without a      Carries a hidden state from earlier
  recurrent hidden-state mechanism.   steps.

  Does not naturally model sequence   Can use context from earlier
  order through recurrence.           elements in a sequence.
  -----------------------------------------------------------------------

##  How an RNN processes text

An RNN processes text word by word, treating each word as an input at a
time step.

Consider the sentence:

`I am Nitish`

  Time step   Current word   Information carried forward
  ----------- -------------- -------------------------------------
  t = 1       I              Initial hidden state `h0`
  t = 2       am             Hidden state from the previous step
  t = 3       Nitish         Hidden state from the previous step

The hidden states are commonly represented as:

-   `h0`: initial hidden state.
-   `h1`: state after processing `"I"`.
-   `h2`: state after processing `"am"`.
-   `h3`: state after processing `"Nitish"`.

The transcript describes the initial hidden state as being initialized
with random numbers. The network then updates its hidden state as it
processes each word.

### Unfolding Through Time

**Unfolding Through Time** means representing the recurrent network as a
sequence of repeated steps, one for each time step. It makes the
recurrent computation easier to understand.

##  Five implementation stages

The project is divided into five stages:

1.  **Load dataset:** Load the CSV containing questions and answers.
2.  **Convert text to embeddings:** Build a vocabulary, assign numerical
    indices to words, and produce 50-dimensional embedding vectors.
3.  **Build RNN architecture:** Create a custom RNN model in PyTorch.
4.  **Train the model:** Train using a loss function and an optimizer.
5.  **Build prediction pipeline:** Accept a new question and generate a
    prediction.

## Vocabulary, Dataset and DataLoader

Neural networks need numerical inputs. The text therefore has to be
converted into numbers.

###  Vocabulary

A vocabulary is a collection of unique words. Each word receives a
numerical index.

Illustrative example (the transcript does not provide this exact
word-to-index mapping):

  Word              Index
  --------------- -------
  unknown token         0
  what                  1
  is                    2
  capital               3
  France                4
  Paris                 5

###  Text-to-indices conversion

The `text_to_indices()` function converts a text sequence into numerical
indices.

Illustrative example:

``` python
question = "What is capital France?"

# Illustrative output only
[1, 2, 3, 4]
```

The transcript says unknown words are replaced with the `unk_token`,
whose index is `0`.

###  `QADataset`

The custom `QADataset` class:

-   Stores the question-answer dataframe.
-   Stores the vocabulary.
-   Uses `text_to_indices()` to convert a question and its answer into
    numerical tensors.
-   Implements `__len__()` to report the number of rows.
-   Implements `__getitem__()` to return an item at a requested index.

###  `DataLoader`

The video uses `batch_size=1`, so each batch contains one
question-answer pair.

The stated reason is that this avoids the need for padding when question
and answer sequences have different lengths.

##  RNN architecture and layer dimensions

The architecture described in the transcript has an embedding layer, an
RNN layer, and a fully connected output layer.

###  Embedding layer

``` python
nn.Embedding(
    num_embeddings=vocab_size,
    embedding_dim=50
)
```

-   `num_embeddings`: number of entries in the vocabulary.
-   `embedding_dim`: number of values in each word vector.
-   The embedding dimension used in the video is **50**.

For a sequence of six word indices, the embedding representation has six
vectors, each with 50 values. With a batch dimension, the shape is
`(1, 6, 50)`.

###  RNN layer

``` python
nn.RNN(
    input_size=50,
    hidden_size=64,
    batch_first=True
)
```

  ------------------------------------------------------------------------
  Parameter                                    Value Meaning
  --------------------- ---------------------------- ---------------------
  `input_size`                                    50 Embedding vector size

  `hidden_size`                                   64 Number of hidden
                                                     units

  `batch_first`                               `True` Batch dimension comes
                                                     first in the
                                                     input/output layout
  ------------------------------------------------------------------------

###  Output layer

The transcript describes a fully connected output layer with **324
neurons**, matching the vocabulary size in the video.

Conceptually, the layer maps the 64-dimensional final hidden
representation to 324 output scores (logits), one for each vocabulary
class.

``` python
nn.Linear(64, 324)
```

## Forward pass and tensor dimensions

Understanding the tensor shapes is an important part of the
implementation.

Assume one question has six tokens.

  -----------------------------------------------------------------------
  Stage                   Shape                   Explanation
  ----------------------- ----------------------- -----------------------
  Input indices           `(1, 6)`                Batch size 1, sequence
                                                  length 6

  Embedding output        `(1, 6, 50)`            Six 50-dimensional word
                                                  vectors

  RNN output              `(1, 6, 64)`            Hidden output at every
                                                  time step

  Final hidden state      `(1, 1, 64)`            One layer, one batch
                                                  item, 64 hidden values

  After `squeeze(0)`      `(1, 64)`               Layer dimension removed

  Linear output           `(1, 324)`              One score for each
                                                  vocabulary class
  -----------------------------------------------------------------------

The RNN returns two values:

``` python
output, hidden = self.rnn(embedded)
```

-   `output` contains the hidden output for every time step.
-   `hidden` contains the final hidden state for each RNN layer and
    direction.

The video uses:

``` python
hidden = hidden.squeeze(0)
```

This removes the first dimension (the layer dimension for the
single-layer RNN), producing a shape suitable for the fully connected
layer.

### Why use a custom `forward()` instead of `nn.Sequential`?

The RNN returns multiple values, and the model needs to select and
reshape the final hidden state before passing it to the linear layer. A
custom `forward()` method gives control over these operations. The
transcript therefore says `nn.Sequential` cannot be used directly for
this forward-pass logic.

##  Model training

The transcript specifies:

-   Loss function: `nn.CrossEntropyLoss()`
-   Optimizer: `torch.optim.Adam`
-   Learning rate: `0.001`
-   Number of epochs: `20`

###  Loss function

``` python
criterion = nn.CrossEntropyLoss()
```

The loss compares the model's class scores with the target class. In
this project, the output classes correspond to vocabulary words.

###  Optimizer

``` python
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)
```

Adam updates the model parameters using gradients calculated during
backpropagation.

###  Training loop

The transcript gives the following training sequence:

``` python
optimizer.zero_grad()

output = model(question)

loss = criterion(output, answer)

loss.backward()

optimizer.step()
```

What each line does:

1.  `optimizer.zero_grad()` clears gradients from the previous update.
2.  `model(question)` runs the forward pass.
3.  `criterion(output, answer)` calculates the loss.
4.  `loss.backward()` computes gradients through backpropagation.
5.  `optimizer.step()` updates the model parameters.

The transcript reports that the total training loss drops substantially
over 20 epochs. It does not provide exact loss values or separate
evaluation metrics.

##  Prediction pipeline

After training, a new question must be converted into the same numerical
format used during training.

### Step 1: Convert the question to indices

``` python
question = text_to_indices(user_question, vocab)
```

### Step 2: Add a batch dimension

``` python
question = question.unsqueeze(0)
```

For example, a one-dimensional sequence of six indices changes from
`(6,)` to `(1, 6)`.

### Step 3: Get logits from the model

``` python
logits = model(question)
```

The transcript gives the output shape as `(1, 324)`.

Logits are raw model scores; they are not probabilities.

### Step 4: Apply Softmax

``` python
probabilities = F.softmax(logits, dim=1)
```

Softmax converts the scores into a probability distribution over the
vocabulary classes.

Mathematically:

\[ P_i = `\frac{e^{z_i}}{\sum_j e^{z_j}}`{=tex} \]

where `z` represents the logits.

### Step 5: Apply a confidence threshold

The video uses an example threshold of `0.5`:

-   If the maximum probability is above the threshold, return the
    corresponding vocabulary word.
-   Otherwise, return `"I don't know"`.

Illustrative decision logic:

``` python
if max_probability > 0.5:
    # Return the predicted vocabulary word
else:
    # Return "I don't know"
```

**Important:** A probability above 0.5 is not proof that the prediction
is correct. The threshold is a rejection rule used by this
demonstration.

## 12. Complete project pipeline

  Stage   Component              Purpose
  ------- ---------------------- ---------------------------------------
  1       CSV dataset            Stores question-answer pairs
  2       Vocabulary             Assigns indices to unique words
  3       `QADataset`            Converts text into numerical tensors
  4       `nn.Embedding`         Converts indices into dense vectors
  5       `nn.RNN`               Processes the sequence
  6       `nn.Linear`            Produces vocabulary-class scores
  7       `CrossEntropyLoss`     Calculates training loss
  8       Adam optimizer         Updates model parameters
  9       Softmax                Converts logits into probabilities
  10      Confidence threshold   Chooses an answer or `"I don't know"`

## 13. Important concepts to revise

  -----------------------------------------------------------------------
  Concept                             Key takeaway
  ----------------------------------- -----------------------------------
  RNN                                 Processes sequential data

  Hidden state                        Carries information from earlier
                                      time steps

  Time step                           One step of sequence processing

  Unfolding Through Time              Represents recurrent processing
                                      across time

  Vocabulary                          Collection of unique words

  `nn.Embedding`                      Maps word indices to dense vectors

  `nn.RNN`                            Processes sequential embeddings

  `squeeze()`                         Removes a dimension of size one

  `CrossEntropyLoss`                  Calculates classification loss

  `backward()`                        Computes gradients

  Adam                                Updates model parameters

  Softmax                             Converts logits into probabilities

  Confidence threshold                Rejects predictions below a chosen
                                      confidence level
  -----------------------------------------------------------------------

## 14. Limitations and details not specified in the transcript

These points are important when interpreting the project accurately:

1.  **Multi-word answers:** The described output layer produces one
    vocabulary-class prediction. The transcript does not explain how
    complete multi-word answers such as `"Albert Einstein"` are
    reconstructed from predictions.
2.  **Unknown questions:** A confidence threshold is used to return
    `"I don't know"`, but the transcript does not establish that this
    reliably detects every out-of-dataset question.
3.  **Small dataset:** The project uses approximately 90--100
    question-answer pairs, so it is a small demonstration rather than a
    general-purpose QA system.
4.  **Evaluation:** The transcript mentions a decreasing training loss
    but does not provide numerical test-set accuracy or other evaluation
    results.

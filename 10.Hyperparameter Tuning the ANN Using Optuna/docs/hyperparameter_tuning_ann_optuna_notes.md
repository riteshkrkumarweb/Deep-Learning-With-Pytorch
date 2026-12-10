# Hyperparameter Tuning the ANN Using Optuna

## 1. Why Do We Need Hyperparameter Tuning?

When building an Artificial Neural Network (ANN), we often choose values
based on intuition:

-   How many hidden layers should the network have?
-   How many neurons should each hidden layer contain?
-   How many epochs should we train for?
-   Which optimizer should we use?
-   What learning rate should we choose?
-   What batch size should we use?
-   What dropout rate should we apply?
-   What weight decay should we use?

For example, choosing 100 epochs, a batch size of 32, a learning rate of
`0.01`, or a dropout rate of `0.3` does not automatically mean those are
the best values.

In real-world projects, important model settings should not be selected
only by intuition. The transcript introduces **experimentation** as the
way to compare different values and find settings that produce better
results.

### Meaning

**Hyperparameter tuning** is the process of trying different values for
a model's hyperparameters and evaluating the resulting model
performance.

### Practical example

Train multiple ANN configurations:

-   One model with 2 hidden layers and another with 5.
-   One model with a learning rate of `0.1` and another with `0.01`.
-   One model with a batch size of 32 and another with 64.

Compare their results to identify promising configurations.

------------------------------------------------------------------------

## 2. What Is Optuna?

The video uses **Optuna** to tune the ANN's hyperparameters.

The transcript describes Optuna as an advanced
hyperparameter-optimization library that can be used for both machine
learning and deep learning. It uses Bayesian-search-based optimization
to suggest parameter values across experiments.

> **Prerequisite mentioned in the video:** The instructor recommends
> learning the basics of Optuna and Bayesian Search before following
> this implementation. The video does not teach Optuna's fundamentals in
> depth.

------------------------------------------------------------------------

## 3. The Eight Hyperparameters Tuned

The video tunes these eight hyperparameters:

  \#   Hyperparameter            What is varied in the video
  ---- ------------------------- ----------------------------------------
  1    Number of hidden layers   Number of hidden layers in the ANN
  2    Neurons per layer         Number of neurons in each hidden layer
  3    Number of epochs          How many training epochs to run
  4    Optimizer                 SGD, Adam, or RMSprop
  5    Learning rate             Learning-rate value
  6    Batch size                16, 32, 64, or 128
  7    Dropout rate              Values from 0.1 to 0.5
  8    Weight decay              Regularization strength (Lambda)

The instructor divides the tuning process into two rounds.

------------------------------------------------------------------------

## 4. Overall Plan: Two Rounds of Tuning

### Round 1 --- Tune the ANN architecture

Only the first two hyperparameters are tuned:

1.  Number of hidden layers.
2.  Number of neurons per layer.

The remaining settings are kept constant.

**Purpose:** Understand how to tune an ANN architecture using Optuna.

### Round 2 --- Tune all eight hyperparameters

The second round tunes all eight hyperparameters together.

**Purpose:** Search across architecture, training, optimizer, and
regularization settings to find a configuration with high accuracy.

------------------------------------------------------------------------

## 5. How Optuna's Workflow Works

The transcript introduces two important Optuna concepts: the **objective
function** and the **study object**.

### 5.1 Objective function

An objective function is defined as:

``` python
def objective(trial):
    ...
```

Optuna passes a `trial` object into this function. The function:

1.  Defines the search space.
2.  Initializes the model.
3.  Initializes training parameters, such as epochs, learning rate,
    loss, and optimizer.
4.  Runs the training loop.
5.  Runs the evaluation loop.
6.  Returns the evaluation accuracy.

### 5.2 Search space

The search space describes which values Optuna is allowed to try.

For example:

``` python
num_hidden_layers = trial.suggest_int(
    "num_hidden_layers", 1, 5
)

neurons_per_layer = trial.suggest_int(
    "neurons_per_layer", 8, 128, step=8
)
```

This tells Optuna to suggest:

-   An integer number of hidden layers from 1 to 5.
-   A neuron count from 8 to 128, moving in steps of 8.

### 5.3 Study object

A **study** represents an optimization experiment in Optuna. It manages
trials and the optimization process.

``` python
study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=10)
```

-   `direction="maximize"` tells Optuna that a higher objective value is
    better.
-   `n_trials=10` asks Optuna to run 10 trials.
-   Each trial calls the objective function with suggested
    hyperparameter values.

------------------------------------------------------------------------

## 6. Round 1 --- Tuning Hidden Layers and Neurons

### 6.1 Define the search space

``` python
def objective(trial):
    num_hidden_layers = trial.suggest_int(
        "num_hidden_layers", 1, 5
    )

    neurons_per_layer = trial.suggest_int(
        "neurons_per_layer", 8, 128, step=8
    )
```

Optuna searches for a suitable number of hidden layers and neurons per
layer.

### 6.2 Build a dynamic ANN

The transcript describes a custom neural network named `MyNN` that:

-   Inherits from `nn.Module`.
-   Receives the number of hidden layers and neurons per layer.
-   Uses a loop to create the hidden layers dynamically.
-   Stores the layers in `nn.ModuleList`.

This allows the architecture to change from one trial to another.

### 6.3 Train and evaluate

The model is initialized and trained inside the objective function. The
evaluation loop calculates accuracy, which is returned by the function.

### 6.4 Run Optuna

``` python
import optuna

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=10)
```

### 6.5 Round 1 results

The transcript reports the following results after 10 trials:

  Result                                         Value
  ------------------------------ ---------------------
  Number of trials                                  10
  Best accuracy                    Approximately 89.3%
  Best number of hidden layers                       3
  Best neurons per layer                           120

**Interpretation:** Among the configurations tried in this round, the
best reported configuration used 3 hidden layers with 120 neurons per
layer.

------------------------------------------------------------------------

## 7. Round 2 --- Tuning All Eight Hyperparameters

In Round 2, Optuna searches across the architecture and the
training-related settings.

### 7.1 Number of hidden layers

The transcript uses the same search range as Round 1:

``` python
num_hidden_layers = trial.suggest_int(
    "num_hidden_layers", 1, 5
)
```

### 7.2 Neurons per layer

``` python
neurons_per_layer = trial.suggest_int(
    "neurons_per_layer", 8, 128, step=8
)
```

### 7.3 Number of epochs

``` python
epochs = trial.suggest_int(
    "epochs", 10, 50, step=10
)
```

Optuna can suggest 10, 20, 30, 40, or 50 epochs.

### 7.4 Learning rate

``` python
learning_rate = trial.suggest_float(
    "learning_rate", 1e-5, 1e-1, log=True
)
```

The learning rate is searched between `0.00001` and `0.1` using a
logarithmic scale.

### 7.5 Dropout rate

``` python
dropout_rate = trial.suggest_float(
    "dropout_rate", 0.1, 0.5, step=0.1
)
```

The possible values are:

-   `0.1`
-   `0.2`
-   `0.3`
-   `0.4`
-   `0.5`

### 7.6 Batch size

``` python
batch_size = trial.suggest_categorical(
    "batch_size", [16, 32, 64, 128]
)
```

Optuna selects one of the listed batch sizes.

### 7.7 Optimizer

``` python
optimizer_name = trial.suggest_categorical(
    "optimizer_name", ["Adam", "SGD", "RMSprop"]
)
```

Optuna chooses one of the three optimizers.

The objective function uses an `if-elif-else` block to initialize the
selected optimizer.

### 7.8 Weight decay

``` python
weight_decay = trial.suggest_float(
    "weight_decay", 1e-5, 1e-3, log=True
)
```

Weight decay is used as the regularization-strength parameter (Lambda)
in the transcript.

------------------------------------------------------------------------

## 8. Important Implementation Detail: Re-create the DataLoader

In Round 2, the batch size is not fixed. Optuna can choose a different
batch size for different trials.

Therefore, the transcript emphasizes that the `DataLoader` must be
created inside the objective function, using the batch size suggested
for that trial.

The optimizer is also selected dynamically using an `if-elif-else`
block, with the chosen `weight_decay`.

**Why this matters:** Each trial must train with the batch size and
optimizer associated with its own suggested hyperparameters.

------------------------------------------------------------------------

## 9. Round 2 Results

The transcript reports these results after 10 trials:

  Hyperparameter / Metric                                     Best reported value
  ------------------------- -----------------------------------------------------
  Number of trials                                                             10
  Best accuracy                                               Approximately 89.7%
  Hidden layers                                                                 4
  Neurons per layer                                                            88
  Epochs                                                                       20
  Learning rate                                               Approximately 0.002
  Dropout rate                                                                0.2
  Batch size                                                                  128
  Optimizer                                                               RMSprop
  Weight decay                Used; exact best value not stated in the transcript

**Interpretation:** In the reported experiment, the best configuration
from Round 2 achieved approximately 89.7% accuracy.

The transcript does not state the exact best weight-decay value in its
results summary.

------------------------------------------------------------------------

## 10. How to Improve the Search

The instructor suggests two ways to improve the tuning process:

### 10.1 Increase the number of trials

The video uses 10 trials in each round and suggests increasing the
number to 50.

More trials allow Optuna to explore more configurations.

### 10.2 Expand the search space

The instructor also suggests widening some ranges, for example:

-   Hidden layers: 1 to 10.
-   Epochs: 10 to 100.

A wider search space allows more configurations to be considered,
although it may also require more computation.

------------------------------------------------------------------------

## 11. Experiment Tracking with MLflow

The video introduces **MLflow** for experiment tracking.

In real-world data science projects, hyperparameter tuning can be
performed alongside experiment tracking. The instructor describes
logging parameters and metrics across 50 runs.

This makes it possible to examine how different hyperparameter values
relate to model accuracy.

### Visualizations mentioned

The transcript mentions:

-   Parallel Coordinates plots.
-   Scatter plots.

### Observations reported in the video

  -----------------------------------------------------------------------
  Hyperparameter                      Observation from the transcript
  ----------------------------------- -----------------------------------
  Number of hidden layers             2 and 3 hidden layers consistently
                                      produced top results, around 90%

  Neurons per layer                   Strong performance was seen in the
                                      range of 100--120

  Epochs                              Around 40--50 epochs performed best

  Optimizer                           SGD and RMSprop achieved top
                                      accuracy

  Dropout rate                        0.1 gave the best performance
  -----------------------------------------------------------------------

**Note:** These observations are from the additional 50-run experiment
discussed in the transcript. They are not the same as the best single
configuration reported for the 10-trial Round 2 experiment.

------------------------------------------------------------------------

## 12. Key Takeaways

1.  Choosing ANN hyperparameters only through intuition is not a
    reliable tuning strategy for real-world projects.
2.  Experimentation helps compare different model configurations.
3.  Hyperparameter tuning applies to both ANN architecture and training
    settings.
4.  Optuna uses an objective function to evaluate each trial.
5.  The `trial` object is used to suggest hyperparameter values from a
    defined search space.
6.  A study manages the optimization process and the number of trials.
7.  Round 1 tunes hidden layers and neurons per layer.
8.  Round 2 tunes all eight hyperparameters.
9.  The DataLoader must be recreated inside the objective function when
    batch size changes between trials.
10. MLflow can track parameters and metrics across experiments.
11. Parallel Coordinates and Scatter plots can help analyze the
    relationship between hyperparameters and accuracy.
12. Increasing trials and expanding the search space are suggested ways
    to explore more configurations.

------------------------------------------------------------------------

## 13. Important Terms

  -----------------------------------------------------------------------
  Term                                Meaning in this lesson
  ----------------------------------- -----------------------------------
  Hyperparameter                      A setting selected before or around
                                      model training, such as learning
                                      rate or batch size

  Hyperparameter tuning               Trying different hyperparameter
                                      values and comparing model
                                      performance

  Search space                        The range or set of values Optuna
                                      is allowed to suggest

  Trial                               One evaluation of a suggested
                                      hyperparameter configuration

  Objective function                  The function that builds, trains,
                                      evaluates, and returns a score for
                                      a trial

  Study                               The Optuna experiment that manages
                                      optimization and trials

  Optimizer                           The algorithm used to update model
                                      parameters during training

  Learning rate                       A training setting that controls
                                      the size of optimizer updates

  Batch size                          Number of training examples
                                      processed in one batch

  Dropout rate                        The dropout setting varied during
                                      the experiment

  Weight decay                        The regularization-strength setting
                                      varied during the experiment

  Experiment tracking                 Recording parameters and metrics
                                      from model runs

  MLflow                              The experiment-tracking tool
                                      introduced in the video
  -----------------------------------------------------------------------

------------------------------------------------------------------------

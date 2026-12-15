# EM Clustering, Perceptron vs Neural Networks, and Self-Taught Learning

Three Jupyter notebooks that implement classic machine-learning models from scratch with NumPy. Each notebook covers one topic:

| Notebook | Topic | What it covers |
|---|---|---|
| `section 1.ipynb` | Document clustering | Multinomial mixture model trained with soft-EM and hard-EM |
| `section 2.ipynb` | Perceptron vs neural networks | Linear model vs 3-layer NN on a synthetic binary task |
| `section 3.ipynb` | Unsupervised learning | Autoencoder features for self-taught classification |

## Requirements

Python 3 with `numpy`, `scipy`, `pandas`, `matplotlib` and `scikit-learn`. The notebooks use scikit-learn only for preprocessing, data splitting and PCA. They implement every model and training loop by hand.

```bash
pip install numpy scipy pandas matplotlib scikit-learn jupyter
jupyter notebook
```

Run each notebook from the repository root, because the notebooks read the data through relative paths (`Dataset_S2_2025/...`). Runs are seeded, so results reproduce exactly.

## Data

| File | Used in | Content |
|---|---|---|
| `Task2A.txt` | Section 1 | 2,373 newsgroup posts from 4 topics, one per line (`label<TAB>text`); the labels are used only to interpret the clusters |
| `Task2B_train.csv`, `Task2B_test.csv` | Section 2 | 2-D points with a binary label |
| `Task2C_labeled.csv`, `Task2C_unlabeled.csv`, `Task2C_test.csv` | Section 3 | Image pixel vectors; the first column is the label |

## Section 1: Document clustering with EM

Requirements covered:

1. **Theory.** Derives the complete-data and incomplete-data log-likelihood. Derives the E-step and M-step updates for soft-EM. Explains why direct MLE is hard and how hard-EM changes the assignment step.
2. **Implementation.** Builds a bag-of-words representation, with one extra preprocessing step: vocabulary filtering (stop words, newsgroup boilerplate, `min_df`, `max_df`). Implements soft-EM and hard-EM from scratch, both using the log-sum-exp trick.
3. **Experiments.** Runs both methods with K = 4 from three random initialisations. Reports the best and mean final log-likelihood and the iterations to convergence, and discusses sensitivity to initialisation.
4. **Interpretation.** Plots both clusterings on the first two principal components. Lists the top 10 words per cluster and compares hard vs soft clustering. Identifies an ambiguous cluster and an ambiguous document.

Results:

| Method | Best log-likelihood | Mean log-likelihood |
|---|---|---|
| Soft-EM | −2,048,750 | −2,056,500 |
| Hard-EM | −2,057,952 | −2,067,243 |

Soft-EM needs 56–79 iterations to converge and hard-EM needs 14–17. The four clusters are medical, space/launch, cryptography, and space/orbit/power.

## Section 2: Perceptron vs neural networks

Requirements covered:

1. **Data exploration.** Plots the train and test sets and judges linear separability. The classes form interleaved diagonal bands, so they are **not** linearly separable.
2. **Perceptron.** Trains an L2-regularised perceptron with and without early stopping (20% validation split, threshold 0.001). Searches a grid over η and λ, selecting on validation only. Early stopping restores the weights from the best validation epoch.
3. **Neural network.** Trains a 3-layer NN with λ = 0.001 and λ = 1.0. Searches K ∈ {5, …, 40} and η ∈ {0.001, 0.01, 0.1}, selecting on validation. Plots the decision boundaries and reports the mean ± std of test error over three random initialisations.
4. **Comparison.** Explains which model matches the data structure, and points to signs of underfitting.

Results:

| Model | Selected hyperparameters | Test error |
|---|---|---|
| Perceptron, no early stopping | η = 0.001, λ = 0.0001 | 0.1210 |
| Perceptron, early stopping | η = 0.01, λ = 1.0 | 0.1245 |
| NN, λ = 0.001 | K = 25, η = 0.1 | 0.0395 (3 seeds: 0.0675 ± 0.0389) |
| NN, λ = 1.0 | K = 5, η = 0.001 | 0.5000 (weights collapse; underfits) |

## Section 3: Self-taught learning with an autoencoder

Requirements covered:

1. **Protocol.** Splits the labeled data 80/20 into train and validation. The autoencoder trains on the unlabeled data plus the labeled training split. Classifiers train on the labeled training split only. Model selection uses validation, and the test set is used once for final evaluation.
2. **Autoencoder study.** Trains with H ∈ {20, 60, 100, 140, 180, 220} and plots the validation reconstruction error, measured as the mean Euclidean norm ‖x − x̂‖₂, against H.
3. **Classifiers.** Compares a baseline NN on raw pixels with a self-taught NN on raw pixels concatenated with the autoencoder hidden features. Selects H on validation error, breaking ties towards the smaller H.
4. **Analysis.** Plots validation error vs H for both classifiers and reports the test-set gap. Checks whether lower reconstruction error means lower classification error, discusses when unlabeled data helps, and tests stability over three seeds.

Results:

| Classifier | Selected H | Test error | 3-seed mean ± std |
|---|---|---|---|
| Baseline | 60 | 0.406 | 0.4140 ± 0.0043 |
| Self-taught | 20 | 0.414 | 0.4167 ± 0.0074 |

Reconstruction error falls steadily from 5.36 at H = 20 to 2.46 at H = 220. Classification error does not follow this trend. On this data, the autoencoder features do not improve on the baseline.

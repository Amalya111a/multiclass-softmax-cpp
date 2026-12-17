# Multinomial Logistic Regression (Softmax) in C++

A from-scratch C++17 implementation of **Multinomial Logistic Regression (Softmax Regression)** trained with **Batch Gradient Descent**, without any external machine learning libraries.

The example classifies wines into **3 cultivars** using **13 chemical features** from the Wine dataset.

## Features

- **Softmax classification** with max-score shifting for numerical stability
- **Cross-entropy loss** (Negative Log Likelihood)
- **Batch Gradient Descent** optimization
- **Z-score feature standardization** computed strictly on the training set (no data leakage)
- **10-fold cross-validation** inside the training set
- **Evaluation metrics:** Confusion matrix, per-class Precision, Recall, F1-score, macro/micro averages, and accuracy

## Dataset

- **Samples:** 178 (80/20 split: 142 train, 36 test; fixed seed `42`)
- **Features:** 13 continuous chemical attributes (`alcohol`, `malic acid`, `ash`, `alcalinity of ash`, `magnesium`, `total phenols`, `flavanoids`, `nonflavanoid phenols`, `proanthocyanins`, `color intensity`, `hue`, `OD280/OD315 of diluted wines`, `proline`)
- **Classes:** 3 (`cultivar0`, `cultivar1`, `cultivar2`)

## Build & Run

Compile with any C++17 compiler:

```bash
g++ -std=c++17 -Wall -Wextra main.cpp -o softmax

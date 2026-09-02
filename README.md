# Handwritten Digit Recognition and Model Optimization

## Project Overview

This project implements and compares three machine learning classification algorithms to recognize handwritten digits. It includes data visualization, model evaluation, and hyperparameter tuning to determine the most effective approach for image-based numerical classification.

## Dataset

The project uses the `digits` dataset provided by the `scikit-learn` library, which is a copy of the test set from the UCI ML hand-written digits dataset.

* **Instances:** 1,797 samples.
* **Features:** 64 attributes per sample, representing an 8x8 pixel image matrix.
* **Values:** Integer pixel intensities ranging from 0 to 16.
* **Missing Values:** None.

## Technologies Used

* **Python**
* **Pandas:** For tabular data manipulation.
* **Matplotlib:** For rendering high-quality SVG grayscale visualizations of the digit matrices.
* **Scikit-learn:** Utilized for the dataset (`load_digits`), data splitting (`train_test_split`), model building (`KNeighborsClassifier`, `GaussianNB`, `SVC`), and performance analysis (`confusion_matrix`, `ConfusionMatrixDisplay`, `classification_report`).

## Methodology

1. **Data Preparation:** The dataset is split into training (75%) and testing (25%) sets using `train_test_split`.
2. **Model Training:** Three distinct classifiers are trained on the dataset:
* **K-Nearest Neighbors (KNN):** Configured with uniform weights and Minkowski distance (Euclidean).
* **Support Vector Classifier (SVC):** Configured with an RBF (Radial Basis Function) kernel, `C=1.0` for regularization, and `gamma='scale'`.
* **Gaussian Naive Bayes (GaussianNB):** Configured without specific prior probabilities and with a default variance smoothing of `1e-09`.


3. **Evaluation:** Models are evaluated based on their accuracy, precision, recall, f1-score, and confusion matrices.

## Results & Model Comparison

A comparative analysis of the three algorithms revealed that SVC and KNN are highly effective for this dataset, while GaussianNB falls short.

* **SVC:** Demonstrated the best overall performance with an accuracy of **98.33%** and the lowest error rate (only 9 misclassifications).
* **KNN:** Achieved a highly competitive accuracy of **97.96%** (11 misclassifications). Both SVC and KNN showed flawless recognition for the digits "0" and "2", achieving an F1-score of 1.00.
* **Gaussian Naive Bayes:** Severely underperformed with an accuracy of **85.74%** and 77 errors. Its core assumption of feature independence does not work well with structured pixel data, resulting in significant difficulties classifying the digits "8" and "9".

## Hyperparameter Optimization

To optimize the KNN model, an experiment was conducted testing odd `k` values from 1 to 30 across 10 different random data splits.

* **Optimal K:** The value `k=1` most frequently produced the best results.
* **Insight:** While `k=1` provides maximum flexibility to separate closely clustered classes perfectly matching the training data, it makes the model highly sensitive to noise. In production environments, slightly higher values (like `k=3` or `k=5`) may be preferred to ensure better generalization and ignore isolated anomalies.

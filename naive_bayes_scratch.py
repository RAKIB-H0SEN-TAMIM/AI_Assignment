import numpy as np
import pandas as pd

# ---------------------------------------------------------
#   1. Naive Bayes Classifier (Gaussian) - FROM SCRATCH
# ---------------------------------------------------------
class NaiveBayesScratch:

    # Training function
    def fit(self, X, y):
        self.classes = np.unique(y)
        self.means = {}
        self.vars = {}
        self.priors = {}

        # compute mean, variance and priors per class
        for c in self.classes:
            X_c = X[y == c]

            self.means[c] = X_c.mean(axis=0)
            self.vars[c] = X_c.var(axis=0) + 1e-6  # prevent division by zero

            self.priors[c] = len(X_c) / len(X)    # P(class)

    # Gaussian probability density function
    def gaussian_pdf(self, x, mean, var):
        numerator = np.exp(-(x - mean)**2 / (2 * var))
        denominator = np.sqrt(2 * np.pi * var)
        return numerator / denominator

    # Compute posterior for one sample
    def predict_single(self, x):
        posteriors = {}

        for c in self.classes:

            # log(P(class)) = log prior
            prior_log = np.log(self.priors[c])

            # likelihood = product of Gaussian probs → converted to sum(log)
            likelihood_log = np.sum(np.log(self.gaussian_pdf(x, 
                                                             self.means[c], 
                                                             self.vars[c])))

            # posterior = prior + likelihood (in log space)
            posteriors[c] = prior_log + likelihood_log

        return max(posteriors, key=posteriors.get)

    # Predict whole dataset
    def predict(self, X):
        return np.array([self.predict_single(x) for x in X])


# ---------------------------------------------------------
#   2. Load Preprocessed Data (from Phase 2)
# ---------------------------------------------------------
X_train = pd.read_csv("X_train.csv").values
y_train = pd.read_csv("y_train.csv").values.ravel()

X_test = pd.read_csv("X_test.csv").values
y_test = pd.read_csv("y_test.csv").values.ravel()

# ---------------------------------------------------------
#   3. Train Model
# ---------------------------------------------------------
model = NaiveBayesScratch()
model.fit(X_train, y_train)

# ---------------------------------------------------------
#   4. Predict
# ---------------------------------------------------------
y_pred = model.predict(X_test)

# ---------------------------------------------------------
#   5. Evaluate Accuracy (Manually)
# ---------------------------------------------------------
accuracy = (y_pred == y_test).mean()
print("Naive Bayes Accuracy =", accuracy)

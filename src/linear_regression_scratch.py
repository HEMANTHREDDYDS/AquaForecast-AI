import numpy as np


class LinearRegressionScratch:

    def __init__(
        self,
        learning_rate=0.01,
        iterations=2000
    ):
        self.learning_rate = learning_rate
        self.iterations = iterations
        self.weights = None
        self.bias = 0.0
        self.loss_history = []

    def fit(self, X, y):

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()

        if X.ndim == 1:
            X = X.reshape(-1, 1)

        n_samples, n_features = X.shape

        self.weights = np.zeros(n_features)

        for _ in range(self.iterations):

            predictions = (
                X @ self.weights + self.bias
            )

            error = predictions - y

            dw = (
                2 / n_samples
            ) * (X.T @ error)

            db = 2 * np.mean(error)

            self.weights -= (
                self.learning_rate * dw
            )

            self.bias -= (
                self.learning_rate * db
            )

            loss = np.mean(error ** 2)

            self.loss_history.append(loss)

        return self

    def predict(self, X):

        X = np.asarray(X, dtype=float)

        if X.ndim == 1:
            X = X.reshape(-1, 1)

        return X @ self.weights + self.bias


if __name__ == "__main__":

    X = np.array([1, 2, 3, 4, 5])

    y = np.array([3, 5, 7, 9, 11])

    model = LinearRegressionScratch()

    model.fit(X, y)

    print("Weights:", model.weights)
    print("Bias:", model.bias)
    print("Prediction:", model.predict([6]))
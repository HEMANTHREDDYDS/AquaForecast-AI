import numpy as np

from src.linear_regression_scratch import (
    LinearRegressionScratch
)


def test_linear_regression():

    X = np.array([1, 2, 3, 4, 5])

    y = np.array([3, 5, 7, 9, 11])

    model = LinearRegressionScratch(
        iterations=10000
    )

    model.fit(X, y)

    prediction = model.predict([6])[0]

    assert abs(prediction - 13) < 0.1


def test_loss_decreases():

    X = np.array([1, 2, 3, 4, 5])

    y = np.array([3, 5, 7, 9, 11])

    model = LinearRegressionScratch()

    model.fit(X, y)

    assert (
        model.loss_history[-1] <
        model.loss_history[0]
    )
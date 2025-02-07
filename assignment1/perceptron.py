import numpy as np

class Perceptron:
    """
    eta: float
        Learning rate between 0.0 and 1.0
    n_iter: int
        Passes over the training dataset
    random_state: int
        Random number generator see for random weight initilization
    """

    def __init__(self, eta: float, n_iter: int, random_state: int):
        self.eta = eta
        self.n_iter = n_iter
        self.random_state = random_state
    
    def fit(self, X, y):
        rgen = np.random.RandomState()
        self.w_ = rgen.normal(loc=0.0, scale=0.01, size=X.shape[1])
        self.b_ = np.float64(0.)
        self.errors_ = []

        for _ in range(self.n_iter):
            errors = 0
            for xi, target in zip(X, y):
                update = self.eta * (target - self.predict(xi))
                self.w_ += update * xi
                self.b_ += update
                errors += int(update != 0.0)
            self.errors_.append(errors)
        return self
    
    def net_input(self, X):
        return np.dot(X, self.w_) + self.b_
    
    def predict(self, X):
        pred = np.where(self.net_input(X) >= 0.0, 1, 0)
        return pred
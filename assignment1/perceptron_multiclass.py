from perceptron import Perceptron


class MulticlassPerceptron:

    def __init__(self, eta: float = .01, n_iter: int = 50, random_state: int = 1):
        self.eta = eta
        self.n_iter = n_iter
        self.random_state = random_state

    
    def fit(X, y):
        num_features = X.shape(1)
        print(num_features)
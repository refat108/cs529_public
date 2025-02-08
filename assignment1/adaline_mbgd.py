import numpy as np
class AdalineMBGD:

    """
    ADAptive LInear NEuron classifier.
    
    Parameters
    ------------
    eta : float
        Learning rate (between 0.0 and 1.0)
    n_iter : int
        Passes over the training dataset.
    random_state : int
        Random number generator seed for random weight initialization.
    
    Attributes
    -----------
    w_ : 1d-array
        Weights after fitting.
    b_ : Scalar  
        Bias unit after fitting.
    losses_ : list
      Mean squared error loss function values in each epoch.

      """
    

    def __init__(self, eta: float = .01, n_iter: int = 50, random_state: int = 1, batch_size: int = 32):
        self.eta = eta
        self.n_iter = n_iter
        self.random_state = random_state
        self.batch_size = batch_size

    def fit(self, X, y):

        """
        X: {array-like}, shape = [n_samples, n_features]
        y: {array-like}, shape = [n_samples]
        """

        self.rgen = np.random.RandomState(self.random_state)
        self.w_ = self.rgen.normal(loc=0.0, scale=0.01, size=X.shape[1])
        self.b_ = np.float64(0.)
        self.losses_ = []
        for _ in range(self.n_iter):
            shuffled_X, shuffled_y = self.shuffle(X, y)
            net_input = self.net_input(shuffled_X)
            output = self.activation(net_input)
            errors = (shuffled_y - output)
            self.w_ += self.eta * 2.0 * shuffled_X.T.dot(errors) / shuffled_X.shape[0]

            self.b_ += self.eta * 2.0 * errors.mean()
            loss = (errors**2).mean()
            self.losses_.append(loss)
        return self
    def net_input(self, X):
        """Calculate Net Input"""
        return np.dot(X, self.w_) + self.b_
    
    def activation(self, X):
        return X

    def predict(self, X):
        return np.where(self.activation(self.net_input(X)) >= 0.5, 1, 0)

    def shuffle(self, X, y):
        if self.batch_size > len(X):
            self.batch_size = len(X)
        r = self.rgen.permutation(self.batch_size)
        return X[r], y[r]
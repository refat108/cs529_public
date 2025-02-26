import numpy as np
class LinearSVC:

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
    

    def __init__(self, eta: float = .001, n_iter: int = 50, random_state: int = 1, C: float = .1, l2_param: int = .01):
        self.eta = eta
        self.n_iter = n_iter
        self.random_state = random_state
        self.C = C
        self.l2_param = l2_param

    def fit(self, X, y):

        """
        X: {array-like}, shape = [n_samples, n_features]
        y: {array-like}, shape = [n_samples]
        """

        rgen = np.random.RandomState(self.random_state)
        self.w_ = rgen.normal(loc=0.0, scale=0.01, size=X.shape[1])
        self.b_ = np.float64(0.)
        self.losses_ = []
        for _ in range(self.n_iter):
            net_input = self.net_input(X)
            

            
        return self
    def net_input(self, X):
        """Calculate Net Input"""
        return np.dot(X, self.w_) - self.b_
    

    def predict(self, X):
        return np.where(self.net_input(X) >= 0, 1, -1)

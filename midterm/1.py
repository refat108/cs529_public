import numpy as np

class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature  # Index of the feature to split on
        self.threshold = threshold  # Threshold value for the split
        self.left = left  # Left subtree
        self.right = right  # Right subtree
        self.value = value  # Leaf node value (mean target value in this region)

class RegressionTree:
    def __init__(self, max_depth=None, min_samples_leaf=1, complexity_control='depth'):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.complexity_control = complexity_control
        self.root = None

    def fit(self, X, y):
        self.root = self._build_tree(X, y, depth=0)

    def _build_tree(self, X, y, depth):
        num_samples, num_features = X.shape

        # Stopping conditions
        if num_samples <= self.min_samples_leaf:
            return Node(value=np.mean(y))
        if self.max_depth is not None and depth >= self.max_depth:
            return Node(value=np.mean(y))

        # Find the best split
        best_feature, best_threshold = self._find_best_split(X, y)
        if best_feature is None:
            return Node(value=np.mean(y))

        # Partition data
        left_indices = X[:, best_feature] <= best_threshold
        right_indices = ~left_indices
        
        left_subtree = self._build_tree(X[left_indices], y[left_indices], depth + 1)
        right_subtree = self._build_tree(X[right_indices], y[right_indices], depth + 1)

        return Node(feature=best_feature, threshold=best_threshold, left=left_subtree, right=right_subtree)

    def _find_best_split(self, X, y):
        num_samples, num_features = X.shape
        if num_samples <= 1:
            return None, None

        best_feature, best_threshold = None, None
        best_sse = float('inf')

        for feature in range(num_features):
            thresholds = np.unique(X[:, feature])
            for threshold in thresholds:
                left_mask = X[:, feature] <= threshold
                right_mask = ~left_mask
                
                if sum(left_mask) < self.min_samples_leaf or sum(right_mask) < self.min_samples_leaf:
                    continue
                
                sse = self._compute_sse(y[left_mask], y[right_mask])
                if sse < best_sse:
                    best_feature, best_threshold, best_sse = feature, threshold, sse
        
        return best_feature, best_threshold

    def _compute_sse(self, y_left, y_right):
        sse_left = np.sum((y_left - np.mean(y_left)) ** 2) if len(y_left) > 0 else 0
        sse_right = np.sum((y_right - np.mean(y_right)) ** 2) if len(y_right) > 0 else 0
        return sse_left + sse_right

    def predict(self, X):
        return np.array([self._predict_sample(x, self.root) for x in X])

    def _predict_sample(self, x, node):
        if node.value is not None:
            return node.value
        if x[node.feature] <= node.threshold:
            return self._predict_sample(x, node.left)
        else:
            return self._predict_sample(x, node.right)

    def decision_path(self, x):
        path = []
        node = self.root
        while node.value is None:
            if x[node.feature] <= node.threshold:
                path.append(f"X[{node.feature}] <= {node.threshold}")
                node = node.left
            else:
                path.append(f"X[{node.feature}] > {node.threshold}")
                node = node.right
        path.append(f"Predict: {node.value}")
        return path

# Sample dataset
X = np.array([[2.5], [3.5], [4.5], [5.5], [6.5]])
y = np.array([1, 2, 2, 3, 3])

# Train the regression tree
tree = RegressionTree(max_depth=3, min_samples_leaf=1)
tree.fit(X, y)

# Predict
sample = np.array([[4.0]])
prediction = tree.predict(sample)
print(f"Prediction: {prediction[0]}")

# Decision Path
path = tree.decision_path(sample[0])
print("Decision Path:", " -> ".join(path))


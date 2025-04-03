from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn. svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score
import numpy as np
import pandas as pd
import idx2numpy

def train_loop(train_images, train_labels, test_images, test_labels, dim_reduction_method = 'PCA'):
    # dim_reduction_method must be PCA or LDA
    if dim_reduction_method != 'PCA' and dim_reduction_method != 'LDA':
        raise Exception("dim_reduction_method must be one of [PCA, LDA]")
    
    # Reshape input images
    train_images = train_images.reshape(train_images.shape[0], -1)
    test_images = test_images.reshape(test_images.shape[0], -1)

    # Components for PCA
    n_components = [50, 100, 200]
    # Components for LDA
    lda_components = [3, 5, 9]

    # Kernel Options
    kernels = ['linear', 'rbf', 'poly']

    # Param grid for GridSearchCV
    c_values = np.logspace(-4, 4, 2)
    degree = np.arange(1, 2)
    gamma = [.0001, .001]
    param_grid = {
        'svc__C': c_values,
        'svc__gamma': gamma,
        'svc__degree': degree,
    }
    results = []
    # for each kernel
    for kernel in kernels:
        # for each component option
        for n in (lda_components if dim_reduction_method == 'LDA' else n_components):
            print(f"Training kernel '{kernel}' for n_components={n} using {'PCA' if dim_reduction_method == 'PCA' else 'LDA'}")
            pipe = Pipeline(
                steps=[('scaler', StandardScaler()), 
                       ('pca', PCA(n_components=n)) if dim_reduction_method == 'PCA' else ('lda', LinearDiscriminantAnalysis()), 
                       ('svc', SVC())])
            search = GridSearchCV(pipe, param_grid, n_jobs=2)
            search.fit(train_images, train_labels)
            best_c = search.best_params_['svc__C']
            best_gamma = search.best_params_['svc__gamma']
            best_degree = search.best_params_['svc__degree']
            
            best_pipe = search.best_estimator_

            pred = best_pipe.predict(test_images)
            accuracy = accuracy_score(test_labels, pred)
            results.append({ 'n_components': n, 
                            'kernel': kernel, 
                            'analysis_mode': 'PCA' if dim_reduction_method == 'PCA' else 'LDA', 
                            'best_c': best_c, 
                            'best_degree': best_degree, 
                            'best_gamma': best_gamma, 
                            'best_score': search.best_score_,
                            'accuracy': accuracy,
                            })
   
    return results

def run_loops(train_images, train_labels, test_images, test_labels):
    results_pca = train_loop(train_images, train_labels, test_images, test_labels, dim_reduction_method='PCA')
    results_lda = train_loop(train_images, train_labels, test_images, test_labels, dim_reduction_method='LDA')
    print("Combining Results")
    for result in results_lda:
        results_pca.append(result)
    print("Returning Results")
    return pd.DataFrame(results_pca)


train_images = idx2numpy.convert_from_file('./mnist/train-images-idx3-ubyte')
train_labels = idx2numpy.convert_from_file('./mnist/train-labels-idx1-ubyte')
test_images = idx2numpy.convert_from_file('./mnist/t10k-images-idx3-ubyte')
test_labels = idx2numpy.convert_from_file('./mnist/t10k-labels-idx1-ubyte')


print ("Training MNIST")
df_mnist = run_loops(train_images, train_labels, test_images, test_labels)
df_mnist.to_csv("minst_train_result.csv")


train_images = idx2numpy.convert_from_file('./fashion/train-images-idx3-ubyte')
train_labels = idx2numpy.convert_from_file('./fashion/train-labels-idx1-ubyte')
test_images = idx2numpy.convert_from_file('./fashion/t10k-images-idx3-ubyte')
test_labels = idx2numpy.convert_from_file('./fashion/t10k-labels-idx1-ubyte')


print("Training Fashion MNIST")

df_fashion = run_loops(train_images, train_labels, test_images, test_labels)
df_fashion.to_csv('mnist_fashion_train_result.csv')
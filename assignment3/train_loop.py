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
import sys

def train_loop(train_images, train_labels, test_images, test_labels):
    
    # Reshape input images
    train_images = train_images.reshape(train_images.shape[0], -1)
    test_images = test_images.reshape(test_images.shape[0], -1)

    # Components for PCA
    n_components = [50, 100, 200]
    # Components for LDA

    # Kernel Options
    kernels = ['linear', 'rbf', 'poly']

    # Param grid for GridSearchCV
    c_values = [.001, .01, .1, 1]
    degree = np.arange(1,5)
    gamma = [.0001, .001, .01, .1]
    param_grid_linear = {
        'svc__C': c_values
    }
    param_grid_rbf = {
        'svc__C': c_values,
        'svc__gamma': gamma,
    }
    param_grid_poly = {
        'svc__C': c_values,
        'svc__gamma': gamma,
        'svc__degree': degree,
    }
    results = []
    # for each kernel
    for kernel in kernels:
        # for each component option
        for n in n_components:
            print(f"Training kernel '{kernel}' for n_components={n} using PCA")
            pipe = Pipeline(
                steps=[('scaler', StandardScaler()), 
                       ('pca', PCA(n_components=n)), 
                       ('svc', SVC(kernel=kernel))])
            if kernel == 'linear':
                current_params = param_grid_linear
            elif kernel == 'rbf':
                current_params = param_grid_rbf
            elif kernel == 'poly':
                current_params = param_grid_poly
            else:
                raise Exception("Unkonwn kernel encountered")
            
            search = GridSearchCV(pipe, current_params, n_jobs=-1, cv=3, verbose=2)
            search.fit(train_images, train_labels)
            best_c = search.best_params_['svc__C']
            best_gamma = None
            if kernel == 'rbf' or kernel == 'poly':
                best_gamma = search.best_params_['svc__gamma']
            best_degree = None if kernel != 'poly' else search.best_params_['svc__degree']
            
            best_pipe = search.best_estimator_

            pred = best_pipe.predict(test_images)
            accuracy = accuracy_score(test_labels, pred)
            results.append({ 'n_components': n, 
                            'kernel': kernel, 
                            'best_c': best_c, 
                            'best_degree': best_degree, 
                            'best_gamma': best_gamma, 
                            'best_score': search.best_score_,
                            'accuracy': accuracy,
                            })
   
    return results

def main(train_images, train_labels, test_images, test_labels):
    results = train_loop(train_images, train_labels, test_images, test_labels)
    return pd.DataFrame(results)


if __name__ == '__main__':
    samples = None
    
    print("Type the number of images to train on:")
    while samples is None:
        try:
            samples = int(input())
        except:
            
            print("Please use integers only")

    print("----------------------------------------")
    print(f"Using {samples} images from each set")
    print("----------------------------------------")
    train_images = idx2numpy.convert_from_file('./mnist/train-images-idx3-ubyte')[0:samples]
    train_labels = idx2numpy.convert_from_file('./mnist/train-labels-idx1-ubyte')[0:samples]
    test_images = idx2numpy.convert_from_file('./mnist/t10k-images-idx3-ubyte')[0:samples]
    test_labels = idx2numpy.convert_from_file('./mnist/t10k-labels-idx1-ubyte')[0:samples]


    print ("Training MNIST")
    df_mnist = main(train_images, train_labels, test_images, test_labels)
    df_mnist.to_csv("minst_train_result.csv")


    train_images = idx2numpy.convert_from_file('./fashion/train-images-idx3-ubyte')[0:samples]
    train_labels = idx2numpy.convert_from_file('./fashion/train-labels-idx1-ubyte')[0:samples]
    test_images = idx2numpy.convert_from_file('./fashion/t10k-images-idx3-ubyte')[0:samples]
    test_labels = idx2numpy.convert_from_file('./fashion/t10k-labels-idx1-ubyte')[0:samples]


    print("Training Fashion MNIST")

    df_fashion = main(train_images, train_labels, test_images, test_labels)
    df_fashion.to_csv('mnist_fashion_train_result.csv')
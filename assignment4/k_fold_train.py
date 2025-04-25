import torch
from FNN import FNN
from load_review_data import load_review_data
from sklearn.model_selection import KFold
from torch.utils.data import ConcatDataset
import torch.nn as nn
import os



if __name__ == '__main__':
    
    try:
        os.mkdir("k_fold_models")
    except:
        pass
    k_folds = 5
    num_epochs = 50
    print("Loading Data...")
    data = load_review_data(1000)
    print("Data Loaded.")
    loss_function = nn.BCELoss()

    train_data = data['train_data']
    test_data = data['test_data']
    init_shape = data['init_shape']

    dataset = ConcatDataset([train_data, test_data])

    results = {}


    kfold = KFold(n_splits=k_folds, shuffle=True)
    print("-"*10)

    for fold, (train_ids, test_ids) in enumerate(kfold.split(dataset)):

        print(f"FOLD {fold}")
        print("-"*10)

        



        model = FNN(init_shape, learning_rate=.0001, weight_decay=1e-5)
        model.reset_weights()

        model.fit(train_data, epochs=num_epochs)

               
        print("Training process has finished. Saving trained model.")

        print("Starting Testing")


        save_path = f'./k_fold_models/model-fold-{fold}.pth'
        model.save_model(save_path)

        correct, total = 0, 0

        accuracy = model.evaluate(test_data)


        print("Accuracy for fold %d: %d %%" % (fold, accuracy))
        print("-"*10)
        results[fold] = accuracy

    print(f'K-FOLD CROSS VALIDATION RESULTS FOR {k_folds} FOLDS')
    print('-'*10)

    sum = 0.0

    for key, value in results.items():
        print(f'Fold {key}: {value} %')
        sum += value
    
    print(f'Average: {sum/len(results.items())} %')
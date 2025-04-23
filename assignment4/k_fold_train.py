import torch
from FNN import FNN
from load_review_data import load_review_data
from sklearn.model_selection import KFold
from torch.utils.data import ConcatDataset
import torch.nn as nn
import os



def reset_weights(m):

    for layer in m.children():
        if hasattr(layer, 'reset_parameters'):
            print(f'Reset trainable parameters of layer = {layer}')
            layer.reset_parameters()

class SimpleFNN(nn.Module):

    def __init__(self, init_shape: int):
        super().__init__()
        self.layers = nn.Sequential(
        torch.nn.Linear(init_shape, 64),
        torch.nn.ReLU(),
        torch.nn.Linear(64, 64),
        torch.nn.ReLU(),
        torch.nn.Linear(64, 64),
        torch.nn.ReLU(),
        torch.nn.Linear(64, 64),
        torch.nn.ReLU(),
        torch.nn.Linear(64, 64),
        torch.nn.ReLU(),
        torch.nn.Linear(64, 64),
        torch.nn.ReLU(),
        torch.nn.Linear(64, 64),
        torch.nn.ReLU(),
        torch.nn.Linear(64, 64),
        torch.nn.ReLU(),
        torch.nn.Linear(64, 64),
        torch.nn.ReLU(),
        torch.nn.Linear(64, 64),
        torch.nn.ReLU(),
        torch.nn.Linear(64, 64),
        torch.nn.ReLU(),
        torch.nn.Linear(64, 64),
        torch.nn.ReLU(),
        torch.nn.Linear(64, 64),
        torch.nn.ReLU(),
        torch.nn.Linear(64, 1),
        torch.nn.Sigmoid()
        )
    def forward(self, x):
        '''Forward Pass'''
        return self.layers(x)


if __name__ == '__main__':
    
    try:
        os.mkdir("k_fold_models")
    except:
        pass
    k_folds = 5
    num_epochs = 25
    print("Loading Data...")
    data = load_review_data(20000)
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

        



        model = SimpleFNN(init_shape)

        model.apply(reset_weights)

        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

        for epoch in range(0, num_epochs):
            current_loss = 0.0

            for i, (input, targets) in enumerate(train_data, 0):

                optimizer.zero_grad()

                outputs = model(input)

                loss = loss_function(outputs.reshape(-1).float(), targets.float())

                loss.backward()

                optimizer.step()

                current_loss += loss.item()

                if i % 500 == 499:
                    print('Loss after mini-batch %5d: %.3f' % (i + 1, current_loss / 500))
                    current_loss = 0.0
        print("Training process has finished. Saving trained modell.")

        print("Starting Testing")


        save_path = f'./k_fold_models/model-fold-{fold}.pth'
        torch.save(model.state_dict(), save_path)

        correct, total = 0, 0

        with torch.no_grad():
            for i, data in enumerate(test_data, 0):

                inputs, targets = data

                outputs = model(inputs)

                _, predicted = torch.max(outputs.data, 1)

                total += targets.size(0)
                correct += (predicted == targets).sum().item()


            print("Accuracy for fold %d: %d %%" % (fold, 100.0 * correct / total))
            print("-"*10)
            results[fold] = 100.0 * (correct / total)

    print(f'K-FOLD CROSS VALIDATION RESULTS FOR {k_folds} FOLDS')
    print('-'*10)

    sum = 0.0

    for key, value in results.items():
        print(f'Fold {key}: {value} %')
        sum += value
    
    print(f'Average: {sum/len(results.items())} %')
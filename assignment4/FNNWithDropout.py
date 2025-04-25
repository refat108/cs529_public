import torch
from torch.utils.data import DataLoader
from torch import Tensor
import sys

class FNNWithDropout:


    def __init__(self, init_shape: int, learning_rate: float = .0001, weight_decay: float = 0, probability: int = .5,):
        self.learning_rate = learning_rate;
        self.weight_decay = weight_decay
        self.init_shape = init_shape
        self.model = self.init_model_(probability)
        self.loss_function = torch.nn.BCELoss()






    def fit(self, train_data: DataLoader, epochs = 50, verbose = 0):
        
        train_loss = []

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        for epoch in range(epochs):
            total_loss = 0.0
            if verbose == 0:
                sys.stdout.write(f"\rEpoch {epoch + 1}/{epochs}")
            self.model.train()
            for (x, y) in train_data:
                output = self.model(x)
                loss = self.loss_function(output.reshape(-1).float(), y.float())
                train_loss.append(loss)
                loss.backward()
                total_loss += loss.item()
                optimizer.step()
                self.model.zero_grad()
            if verbose == 1:
                print(f"Epoch {epoch + 1}/{epochs}: Training Loss = {total_loss}")
            else:
                sys.stdout.flush()
        print()

    def predict(self, input: Tensor):
        output = self.model(input)
        preds = (output > .5).int()
        return preds
    
    def evaluate(self, test_data: DataLoader):
        size = len(test_data.dataset)

        self.model.eval()
        test_loss = 0
        correct = 0

        with torch.no_grad():
            for (x, y) in test_data:
                y_predicted = self.model(x)

                test_loss += self.loss_function(y_predicted.reshape(-1).float(), y.float()).item()
                pred = (y_predicted > .5).int()
                correct += pred.eq(y.view_as(pred)).sum().item()
        test_loss /= len(test_data.dataset)
        accuracy = 100. * correct / size
        print("------------------------------------------------")
        print(f"Test Accuracy: {correct}/{size} ({accuracy}%)")
        print("------------------------------------------------")
        return accuracy



    def init_model_(self, probability: float):

            
        model = torch.nn.Sequential(
                torch.nn.Linear(self.init_shape, 128),
                torch.nn.ReLU(),
                torch.nn.Dropout(p=probability),
                torch.nn.Linear(128, 128),
                torch.nn.ReLU(),
                torch.nn.Dropout(p=probability),
                torch.nn.Linear(128, 64),
                torch.nn.ReLU(),
                torch.nn.Dropout(p=probability),
                torch.nn.Linear(64, 32),
                torch.nn.ReLU(),
                torch.nn.Dropout(p=probability),
                torch.nn.Linear(32, 32),
                torch.nn.ReLU(),
                torch.nn.Dropout(p=probability),
                torch.nn.Linear(32, 1),
                torch.nn.ReLU(),
                torch.nn.Sigmoid()
            )
        return model
    

    
            
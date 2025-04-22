from torch.utils.data import DataLoader
from torch import Tensor
import torch
import sys

class BaseModel:


    def __init__(self, learning_rate = .1, dropout = False, loss = 'adam'):
        self.learning_rate = learning_rate
        self.dropout = dropout
        self.loss = loss
        self.model = None
        self.loss_function = torch.nn.BCELoss()
        self.train_loss = []

    def fit(self, train_data: DataLoader, init_shape, epochs = 50):
        if self.model == None:
            net = torch.nn.Sequential(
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
            self.model = net
        
        
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)

        epochs = 50


        for epoch in range(epochs):
            total_loss = 0.0
            self.model.train()
            for (x, y) in train_data:
                output = self.model(x)
                loss = self.loss_function(output.reshape(-1).float(), y.float())
                self.train_loss.append(loss)
                loss.backward()
                total_loss += loss.item()
                optimizer.step()
                self.model.zero_grad()

            print(f"Epoch {epoch + 1}: Training Loss = {total_loss}")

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
        acc = 100. * correct / size
        print(f"Test Accuracy: {correct}/{size} ({acc}%)")
        return acc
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

    def fit(self, train_data: DataLoader, init_shape, epochs = 50):
        if self.model == None:
            net = torch.nn.Sequential(
            torch.nn.Linear(init_shape, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 10),
            torch.nn.Softmax(dim=1)
        )
            self.model = net
        
        L = torch.nn.CrossEntropyLoss()
        if self.loss == 'adam':
            optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        elif self.loss == 'sgd':
            optimizer = torch.optim.SGD(self.model.parameters(), lr=self.learning_rate)

        train_loss = []


        for epoch in range(epochs):
            sys.stdout.write(f"\rEpoch {epoch + 1}/{epochs}")
            for (x, y) in train_data:
                output = self.model.forward(x.view(-1, init_shape))
                loss = L(output, y)
                train_loss.append(loss)

                loss.backward()
                optimizer.step()
                self.model.zero_grad()
            sys.stdout.flush()

    def predict(self, X: Tensor):
        if self.model == None:
            raise Exception("Model not instantiated. Fit before using predict.")
        preds = self.model(X)
        classes = torch.argmax(preds, dim=1)
        return classes
from Data_Loaders import Data_Loaders
from Networks import Action_Conditioned_FF

import torch
import torch.nn as nn
import matplotlib.pyplot as plt

loss_function = nn.MSELoss()

def train_model(no_epochs):
    batch_size = 16
    data_loaders = Data_Loaders(batch_size)
    model = Action_Conditioned_FF()
    #before any training. evaluate the loss and put it in as the first value to losses with the test data.
    training_losses = []
    testing_losses = []
    print("before eval")
    min_loss = model.evaluate(model, data_loaders.test_loader, loss_function)
    print("min loss")
    print(min_loss)
    testing_losses.append(min_loss)
    train_loss = model.evaluate(model, data_loaders.train_loader, loss_function)
    training_losses.append(train_loss)
    print("train loss")
    print(train_loss)
    #print("stop here and see if we have same")

    #optimizer = torch.optim.SGD(model.parameters(), lr=.01)
    optimizer = torch.optim.Adam(model.parameters(), lr=.01)
    #print(model)
    #print(model.input_to_hidden.weight)
    #print(model.input_to_hidden.bias)

    best_weights = 100.0
    for epoch_i in range(no_epochs):
        model.train() #lets train
        for idx, sample in enumerate(data_loaders.train_loader): # sample['input'] and sample['label']
            x, y = sample['input'], sample['label']
            optimizer.zero_grad()
            y_hat = model.forward(x)
            loss = loss_function(y,y_hat) #(expected, observed)
            loss.backward()
            optimizer.step()
            
        #tell it we are testing
        model.eval()
        test_loss = model.evaluate(model, data_loaders.test_loader, loss_function) #test it against data it has not seen yet
        testing_losses.append(test_loss)
        train_loss = model.evaluate(model, data_loaders.train_loader, loss_function) #test it against data it has not seen yet
        training_losses.append(train_loss)
        print(f'epoch number: {epoch_i} value of current test loss: {test_loss}')

        #prevent over fitting. If ephoch 50 was good and we run 100 more we would stop updating at 50
        if test_loss < best_weights:
            print("new best")
            torch.save(model.state_dict(), "saved/saved_model.pkl")
            best_weights = test_loss
            #  Generate a plot with these lines at the end.
    #plt.plot(train_losses, 'b')

    plt.plot(training_losses, 'b')
    plt.plot(testing_losses, 'r')
    plt.show()
        #consider training toward the misses. accumulate misses then train to those...

if __name__ == '__main__':
    no_epochs = 1000
    train_model(no_epochs)

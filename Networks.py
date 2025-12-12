import torch
import torch.nn as nn
from Data_Loaders import Data_Loaders

class Action_Conditioned_FF(nn.Module):
    def __init__(self,input_size=6,hidden1_size=12,hidden2_size=9,output_size=1):
        super(Action_Conditioned_FF, self).__init__()
        self.input_size = input_size
        self.input_to_hidden = nn.Linear(input_size, hidden1_size)
        self.nonlinear_activation = nn.Sigmoid()
        #self.nonlinear_activation = nn.LeakyReLU(negative_slope=0.01)
        self.hidden1_to_hidden2 = nn.Linear(hidden1_size,hidden2_size)
        self.hidden2_to_output = nn.Linear(hidden2_size,output_size)

# STUDENTS: __init__() must initiatize nn.Module and define your network's
# custom architecture

    def forward(self, network_input):
        output = self.input_to_hidden(network_input)
        output = self.nonlinear_activation(output)
        output = self.hidden1_to_hidden2(output)
        network_output = self.hidden2_to_output(output)
        return network_output
    
# STUDENTS: forward() must complete a single forward pass through your network
# and return the output which should be a tensor

    def evaluate(self, model, test_loader, loss_function):
            loss = 0
            count = 0
            for idx, sample in enumerate(test_loader):
                input_, target = sample['input'], sample['label']
                loss = loss + loss_function(model.forward(input_),target)
                count += 1
            return float(loss / count)
    
# STUDENTS: evaluate() must return the loss (a value, not a tensor) over your testing dataset. Keep in
# mind that we do not need to keep track of any gradients while evaluating the
# model. loss_function will be a PyTorch loss function which takes as argument the model's
# output and the desired output.
def main():
    batch_size = 16
    data_loaders = Data_Loaders(batch_size)
    model = Action_Conditioned_FF()
    learning_rate = .01
    loss_function = nn.MSELoss()
    final = model.evaluate(model,data_loaders.test_loader,loss_function)

if __name__ == '__main__':
    main()

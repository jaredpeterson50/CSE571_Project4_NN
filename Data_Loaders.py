import torch
import torch.utils.data as data
import torch.utils.data.dataset as dataset
import numpy as np
import pickle
from sklearn.preprocessing import MinMaxScaler, StandardScaler

class Nav_Dataset(dataset.Dataset):
    def __init__(self):
        self.data = np.genfromtxt('saved/training_data.csv', delimiter=',')# 15% collisions1,800 of the 12,000 have collisions. that is 1/6 we want 1/2 so we remove all but 2,000 non collisions
        # STUDENTS: it may be helpful for the final part to balance the distribution of your collected data
        # normalize data and save scaler for inference
        self.scaler = MinMaxScaler()
        self.normalized_data = self.scaler.fit_transform(self.data) #fits and transforms
        pickle.dump(self.scaler, open("saved/scaler.pkl", "wb")) #save to normalize at inference
        
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):  
        x = self.data[idx,0:6]
        y = self.data[idx,[6]]
        x=np.array(x, dtype=np.float32)
        y=np.array(y, dtype=np.float32)
        if not isinstance(idx, int):
            print("NOT INSTANCE")
            idx = idx.item()
        label = torch.tensor(y, dtype=torch.float32)
        obj = {'input':torch.tensor(self.normalized_data[idx][0:6],dtype=torch.float32),'label':label}
        return obj
# STUDENTS: for this example, __getitem__() must return a dict with entries {'input': x, 'label': y}
# x and y should both be of type float32. There are many other ways to do this, but to work with autograding
# please do not deviate from these specifications.


class Data_Loaders():
    def __init__(self, batch_size):
        self.nav_dataset = Nav_Dataset()
        # 80/20 split for training and testing
        train_dataset, test_dataset = torch.utils.data.random_split(self.nav_dataset, [0.8, 0.2])
        self.train_loader = data.DataLoader(batch_size=batch_size, dataset=train_dataset)
        self.test_loader = data.DataLoader(batch_size=batch_size, dataset=test_dataset)

# STUDENTS: randomly split dataset into two data.DataLoaders, self.train_loader and self.test_loader
# make sure your split can handle an arbitrary number of samples in the dataset as this may vary

def main():
    pass

if __name__ == '__main__':
    main()
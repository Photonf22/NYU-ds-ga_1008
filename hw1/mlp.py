import cv2 as cv
import numpy as np
import torch
from torch import nn,optim
from torchvision import transforms
from torchvision.models import VGG13_BN_Weights, vgg13_bn
from tqdm import tqdm
from sklearn.model_selection import train_test_split
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class MLP:
    def __init__(
        self,
        linear_1_in_features=2,
        linear_1_out_features=20,
        f_function='relu',
        linear_2_in_features=20,
        linear_2_out_features=5,
        g_function='identity'
    ):
        """
        Args:
            linear_1_in_features: the in features of first linear layer
            linear_1_out_features: the out features of first linear layer
            linear_2_in_features: the in features of second linear layer
            linear_2_out_features: the out features of second linear layer
            f_function: string for the f function: relu | sigmoid | identity
            g_function: string for the g function: relu | sigmoid | identity
        """
        self.f_function = f_function
        self.g_function = g_function

        self.parameters = dict(
            W1 = torch.randn(linear_1_out_features, linear_1_in_features),
            b1 = torch.randn(linear_1_out_features),
            W2 = torch.randn(linear_2_out_features, linear_2_in_features),
            b2 = torch.randn(linear_2_out_features),
        )
        self.grads = dict(
            dJdW1 = torch.zeros(linear_1_out_features, linear_1_in_features),
            dJdb1 = torch.zeros(linear_1_out_features),
            dJdW2 = torch.zeros(linear_2_out_features, linear_2_in_features),
            dJdb2 = torch.zeros(linear_2_out_features),
        )

        # put all the cache value you need in self.cache
        self.cache = dict()
    def forward_relu(self, x):
        return torch.relu(x)
    
    def forward_identity(self, x):
        return x

    def forward_sigmoid(self, x):
        return torch.sigmoid(x)
    
    def forward(self, x):
        # TODO: Implement the forward function
        loss = 0.0
        self.linear_1_in_features = x.size(1)
        linear1 = x @ self.W1 + self.b1
        self.linear_1_out_features = linear1.shape(1)
        self.linear_1_out_features = linear1.shape(1)
        """
        Args:
            x: tensor shape (batch_size, linear_1_in_features)
        """
        # First non linear function
        # Linear
        if self.g_function == 'identity':
            probs1= self.forward_identity(linear1)
        # ReLU
        elif self.g_function == 'relu':
            probs1= self.forward_relu(linear1)
        # Sigmoid    
        elif self.g_function == 'sigmoid':
            probs1= self.forward_sigmoid(linear1)
        
        linear2 = probs1 @ self.W2 + self.b2
        self.linear_2_out_features = linear2.shape(1)
        self.linear_2_out_features = linear2.shape(1)
        # Second non linear function 
        # Linear
        if self.g_function == 'identity':
            probs2= self.forward_identity(linear2)
        # ReLU
        elif self.g_function == 'relu':
            probs2= self.forward_relu(linear2)
        # Sigmoid    
        elif self.g_function == 'sigmoid':
            probs2= self.forward_sigmoid(linear2)

        self.cache = dict(probs1=probs1, probs2=probs2, slinear1=linear1, linear2=linear2)
        
        return linear2
        #pass
    
    def backward(self, dJdy_hat):
        """
        Args:
            dJdy_hat: The gradient tensor of shape (batch_size, linear_2_out_features)
        """
        # TODO: Implement the backward function
        #pass

        # Linear
        # Sigmoid
        # ReLU
        batch_size = dJdy_hat.shape[0]
        self.grads['dJdW2'] = self.dJdy_hat * self.cache['linear2']
        self.grads['dJdb2'] = 

        return  
    
    def clear_grad_and_cache(self):
        for grad in self.grads:
            self.grads[grad].zero_()
        self.cache = dict()

def mse_loss(y, y_hat):
    """
    Args:
        y: the label tensor (batch_size, linear_2_out_features)
        y_hat: the prediction tensor (batch_size, linear_2_out_features)

    Return:
        J: scalar of loss
        dJdy_hat: The gradient tensor of shape (batch_size, linear_2_out_features)
    """
    # TODO: Implement the mse loss
    batch_size = y_hat.shape[1]
    J = (1/batch_size) * torch.sum(torch.pow(y - y_hat,2))
    dJdy_hat = (2/batch_size) * (y_hat - y)
    return J, dJdy_hat

def bce_loss(y, y_hat):
    """
    Args:
        y_hat: the prediction tensor
        y: the label tensor
        
    Return:
        loss: scalar of loss
        dJdy_hat: The gradient tensor of shape (batch_size, linear_2_out_features)
    """
    eps = 1e-7
    p = y_hat.clamp(eps, 1.0 - eps)
    # elementwise BCE, then mean over all elements
    J = (-y * torch.log(p) - (1.0 - y) * torch.log(1.0 - p)).mean()
    # d/dp BCE = (p - y) / (p*(1-p)); include averaging factor 1/(B*K)
    B, K = y.shape
    scale = 1.0 / (B * K)
    dJdy_hat = scale * (p - y) / (p * (1.0 - p))
    return J, dJdy_hat

    # return loss, dJdy_hat


if __name__ == "__main__":
    #main()










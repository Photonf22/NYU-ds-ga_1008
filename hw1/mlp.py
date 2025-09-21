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
    
    #  forward relu which is just max() function that clamps input
    def forward_relu(self, x):
        return torch.clamp(x, min=0.0)
    # identity function, output is the same as input
    def forward_identity(self, x): 
        return x
    #  using torch sigmoid function so we don't have to do it which we could if needed
    def forward_sigmoid(self, x):
        return torch.sigmoid(x)
    
    def forward(self, x):
        # TODO: Implement the forward function
        # general forward pass for neural network
        # this should be able to do a forward pass depending on how the
        # neural network is set up, by switching between different activation functions/ non-linear functions
        loss = 0.0
        self.linear_1_in_features = x.size(1)
        # first linear pass through the network
        linear1 = x @ self.parameters['W1'].t() + self.parameters['b1']
        self.linear_1_out_features = linear1.size(1)
        self.linear_1_out_features = linear1.size(1)
        """
        Args:
            x: tensor shape (batch_size, linear_1_in_features)
        """
        # First non linear function pass
        # identity
        if self.f_function == 'identity':
            probs1= self.forward_identity(linear1)
        # ReLU
        elif self.f_function == 'relu':
            probs1= self.forward_relu(linear1)
        # Sigmoid    
        elif self.f_function == 'sigmoid':
            probs1= self.forward_sigmoid(linear1)
        
        # second linear pass through the network 
        linear2 = probs1 @ self.parameters['W2'].t() + self.parameters['b2']
        self.linear_2_out_features = linear2.size(1)
        self.linear_2_out_features = linear2.size(1)

        # Second non linear function pass
        # identity
        if self.g_function == 'identity':
            probs2= self.forward_identity(linear2)
        # ReLU
        elif self.g_function == 'relu':
            probs2= self.forward_relu(linear2)
        # Sigmoid    
        elif self.g_function == 'sigmoid':
            probs2= self.forward_sigmoid(linear2)

        # pushing all dictionary values to the cache for use in backwards pass
        self.cache = dict(x=x, probs1=probs1, probs2=probs2, linear1=linear1, linear2=linear2)
        
        return probs2

    # backkward pass or derivative of last non linear function w/ respect to weights
    def backward_relu(self,x,h2): # h2 is the input to relu function from forward pass
        dJdW = x * (h2 > 0).to(h2.dtype)
        return dJdW
    # same thing if it's identity function
    def backward_identity(self,x):
        return x
    # sigmoid backward pass uses the same thing which is using the input to this function 
    # from the forward pass
    def backward_sigmoid(self,x,h2):
        return x * (h2 * (1.0 - h2))
    # general function to use all non linear functions provided
    def backward(self, dJdy_hat):
        """
        Args:
            dJdy_hat: The gradient tensor of shape (batch_size, linear_2_out_features)
        """
        # TODO: Implement the backward function
        # getting cached values from cache to use in backward pass calculation
        linear2, linear1, probs2, probs1,x = self.cache['linear2'], self.cache['linear1'], self.cache['probs2'], self.cache['probs1'],self.cache['x']
        
        # second non linear layer
        batch_size = dJdy_hat.numel()                       # getting total number of elements in backward pass
        if self.g_function == 'identity':                   # identity
            tmp = self.backward_identity(dJdy_hat)
        elif self.g_function == 'relu':                     # ReLU
            tmp = self.backward_relu(dJdy_hat,linear2)
        elif self.g_function == 'sigmoid':                  # Sigmoid
            tmp = self.backward_sigmoid(dJdy_hat,probs2)      
        
        # calculating w2 after going through last non linear function unless it was the identity function
        self.grads["dJdW2"] += tmp.t() @ probs1
        self.grads["dJdb2"] += tmp.sum(dim=0)  # sum all thhe values too get bias 2
        # derivative up to after last linear layer to be used to go into first non linear layer
        dJdtmp = tmp.matmul(self.parameters['W2'])
        
        # first non linear layer
        if self.f_function == 'identity':                   # identity
            tmp2 = self.backward_identity(dJdtmp)
        elif self.f_function == 'relu':                     # ReLU
            tmp2 = self.backward_relu(dJdtmp,linear1)
        elif self.f_function == 'sigmoid':                  # Sigmoid
            tmp2 = self.backward_sigmoid(dJdtmp,probs1)     

        # again reuse output from going on first non linear layer backwards to calculate partial derivative W1 from first linear layer
        self.grads["dJdW1"] += tmp2.t() @ x
        self.grads["dJdb1"] += tmp2.sum(dim=0)  # sum all the values to get bias 1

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
    batch_size = y_hat.numel()      # total number of elements in this y tilde batch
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
    eps = 1e-6
    p = y_hat.clamp(eps, 1.0 - eps)
    J = (-y * torch.log(p) - (1.0 - y) * torch.log(1.0 - p)).mean() # element wise calculation of bce
    B, K = y.shape
    scale = 1.0 / (B * K)   # scaling factor with respect to shape of target y
    dJdy_hat = scale * (p - y) / (p * (1.0 - p))
    return J, dJdy_hat
    # return loss, dJdy_hat
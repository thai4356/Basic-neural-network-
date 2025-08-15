import torch
import matplotlib.pyplot as plt
import seaborn as sns
import torch.nn.functional as F
import torch.nn as nn
from torch.optim import SGD

input_doses = torch.linspace(start=0, end=1, steps=11)
# cac tham so da duoc khoi tao va toi uu ( chua dung back propogation de toi uu)
class BasicNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.w00 = nn.Parameter(torch.tensor(1.7) , requires_grad=False)
        self.b00 = nn.Parameter(torch.tensor(-0.85), requires_grad=False)
        self.w01 = nn.Parameter(torch.tensor(-40.8), requires_grad=False)

        self.w10 = nn.Parameter(torch.tensor(12.6), requires_grad=False)
        self.b10 = nn.Parameter(torch.tensor(0), requires_grad=False)
        self.w11 = nn.Parameter(torch.tensor(2.7), requires_grad=False)

        self.final_bias = nn.Parameter(torch.tensor(-16.), requires_grad=False)

    def forward(self, input):
        input_to_top_relu = input * self.w00 + self.b00
        top_relu_output = F.relu(input_to_top_relu)
        scaled_top_relu_output = top_relu_output * self.w01

        input_to_bottom_relu = input * self.w10 + self.b10
        bottom_relu_output = F.relu(input_to_bottom_relu)
        scaled_bottom_relu_output = bottom_relu_output * self.w11

        input_to_final_relu = scaled_top_relu_output + scaled_bottom_relu_output + self.final_bias

        output = F.relu(input_to_final_relu)
        return output

input_doses = torch.linspace(start=0,end = 1 , steps =11 )
input_doses
# tensor([0 , 0.1 ,0.2 ,0.23,0.4,0.5,0.6,0.7,0.8,0.9,1.0],dtype = torch.float)
model = BasicNN()
output_val = model(input_doses)
sns.set_theme(style='whitegrid')

sns.lineplot(x = input_doses, y = output_val,color='red',linewidth=2.5)
plt.ylabel('effectiveness')
plt.xlabel('doses')
plt.show()

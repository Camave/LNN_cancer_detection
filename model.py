import torch.nn as nn
import torch   
from ncps.torch import CfC
from ncps.wirings import AutoNCP
import torch.nn.functional as F

class LNN(nn.Module):
    def __init__(self, in_features, units, out_features):
        super().__init__()
        wiring = AutoNCP(units, out_features)
        self.cfc = CfC(in_features, wiring, batch_first=True)
        
    
    def forward(self, x):
        out, _ = self.cfc(x)
        return out

class LNN_2(nn.Module):
    def __init__(self, in_features, units, out_features,sequence_length):
        super().__init__()
        self.seq_length = sequence_length
        self.in_features = in_features

        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=2)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=5, stride=2, padding=2)
        self.conv4 = nn.Conv2d(64, 128, kernel_size=5, stride=2, padding=2)
        self.bn2 = nn.BatchNorm2d(128)
        
        wiring = AutoNCP(units, out_features)
        self.cfc = CfC(in_features, wiring, batch_first=True)


    def forward(self, x):
        x = F.relu(self.conv1(x))  # Ajouter ReLU
        x = F.relu(self.bn1(self.conv2(x)))
        x = F.relu(self.conv3(x))
        x = F.max_pool2d(F.relu(self.bn2(self.conv4(x))),(2,2))

        x = x.view(-1, self.seq_length, self.in_features)
        out, _ = self.cfc(x)
        out = out[:, -1, :]  # Prendre la sortie du dernier pas de temps
        return out
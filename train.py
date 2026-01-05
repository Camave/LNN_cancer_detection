import medmnist
from medmnist import BreastMNIST
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from model import LNN, LNN_2
import torch

download = False
batch_size = 32
in_features=16
units=19
out_features=2
sequence_length=32
lr=0.0001
epochs = 75

# Définir les transformations des données
data_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[.5], std=[.5])
])

# Charger les ensembles de données
train_dataset = BreastMNIST(split='train',transform=data_transform, download=download)
val_dataset = BreastMNIST(split='val',transform=data_transform, download=download)
test_dataset = BreastMNIST(split='test',transform=data_transform, download=download)
# visulisation = BreastMNIST(split='train', download=False)

# Encapsuler les données dans des DataLoaders
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# image, label = visulisation[0]
# plt.imshow(image)
# plt.title(f'Première image - Label: {label}')
# plt.show()

model = LNN_2(in_features, units, out_features, sequence_length)
print(sum(p.numel() for p in model.parameters()), "parameters")
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr)
for epoch in range(epochs):
    model.train()
    total_loss_train = 0
    for i, (image, label) in enumerate(train_loader):
        outputs = model(image)
        labels = label.view(-1)
        loss = criterion(outputs, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss_train += loss.item()
    avg_loss_train = total_loss_train / len(train_loader)
    total_loss_val = 0
    if (epoch+1) % 5 == 0:
        model.eval()
        with torch.no_grad():
            for image, label in val_loader:
                outputs = model(image)
                labels = label.view(-1)
                loss = criterion(outputs, labels)
                total_loss_val += loss.item()
        avg_loss_val = total_loss_val / len(val_loader)
        print(f'Epoch [{epoch+1}/{epochs}], Train Loss: {avg_loss_train:.4f}, Val Loss: {avg_loss_val:.4f}')
    else:
         print(f'Epoch [{epoch+1}/{epochs}], Train Loss: {avg_loss_train:.4f}')

model.eval()
correct = 0
total = 0
with torch.no_grad():
    for image, label in test_loader:
        outputs = model(image)
        predicted = torch.argmax(outputs, dim=1)
        total += label.size(0)
        for i in range(label.size(0)):
            if predicted[i] == label[i]:
                correct += 1
accuracy_test = 100 * correct / total
print(f'Accuracy on test set: {accuracy_test}%')
correct = 0
total = 0
with torch.no_grad():
    for image, label in val_loader:
        outputs = model(image)
        predicted = torch.argmax(outputs, dim=1)
        total += label.size(0)
        for i in range(label.size(0)):
            if predicted[i] == label[i]:
                correct += 1
accuracy_val = 100 * correct / total

print(f'Accuracy on val set: {accuracy_val}%')
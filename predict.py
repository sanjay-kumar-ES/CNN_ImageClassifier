import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

# =====================================================
# 🚀 CNN Image Classifier - Prediction Script
# =====================================================

# 🔹 Define same model architecture used during training
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.fc1 = nn.Linear(64 * 8 * 8, 512)
        self.fc2 = nn.Linear(512, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 64 * 8 * 8)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# 🔹 CIFAR-10 class names
classes = ('plane', 'car', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck')

# 🔹 Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🔹 Using device: {device}")

# 🔹 Initialize model and load trained weights
model = SimpleCNN().to(device)
model.load_state_dict(torch.load("cnn_model.pth", map_location=device))
model.eval()
print("✅ Model loaded successfully!")

# 🔹 Image transformations (same as training)
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

# =====================================================
# 🔹 Function to predict image class
# =====================================================
def predict_image(image_path):
    image = Image.open(image_path).convert('RGB')
    img_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img_tensor)
        _, predicted = torch.max(outputs.data, 1)

    print(f"🖼️ Image: {image_path}")
    print(f"🔍 Predicted Class: {classes[predicted.item()]}")
    return classes[predicted.item()]

# =====================================================
# 🔹 Example usage
# =====================================================
if __name__ == "__main__":
    # Replace this path with your own test image
    img_path = "test_image.jpg"
    predict_image(img_path)

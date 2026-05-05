# ==========================================
# COLAB PRESENTATION: SYNTHETIC DATA GENERATION
# ==========================================
from google.colab import drive
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import os

# 1. Mount Drive to access the saved model
drive.mount('/content/drive')

# 2. Configuration
IMG_SIZE, Z_DIM, W_DIM, LABEL_EMB_DIM, N_CLASSES = 64, 128, 256, 64, 5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 3. GENERATOR ARCHITECTURE (The Skeleton)
# ==========================================
class MappingNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(N_CLASSES, LABEL_EMB_DIM)
        layers = []
        in_dim = Z_DIM + LABEL_EMB_DIM
        for _ in range(6):
            layers.extend([nn.Linear(in_dim, W_DIM), nn.LeakyReLU(0.2)])
            in_dim = W_DIM
        self.mlp = nn.Sequential(*layers)
    def forward(self, z, y):
        x = torch.cat([z, self.embedding(y)], dim=1)
        x = x / torch.sqrt(torch.mean(x ** 2, dim=1, keepdim=True) + 1e-8)
        return self.mlp(x)

class AdaIN(nn.Module):
    def __init__(self, in_channel, w_dim):
        super().__init__()
        self.norm = nn.InstanceNorm2d(in_channel)
        self.style_scale = nn.Linear(w_dim, in_channel)
        self.style_shift = nn.Linear(w_dim, in_channel)
    def forward(self, x, w):
        scale = self.style_scale(w).unsqueeze(-1).unsqueeze(-1) + 1.0
        shift = self.style_shift(w).unsqueeze(-1).unsqueeze(-1)
        return scale * self.norm(x) + shift

class NoiseInjection(nn.Module):
    def __init__(self, channel):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1, channel, 1, 1))
    def forward(self, x):
        return x + self.weight * torch.randn(x.size(0), 1, x.size(2), x.size(3), device=x.device)

class SelfAttention(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.q = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.k = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.v = nn.Conv2d(in_channels, in_channels, 1)
        self.gamma = nn.Parameter(torch.zeros(1))
    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.q(x).view(B, -1, H * W).permute(0, 2, 1), self.k(x).view(B, -1, H * W), self.v(x).view(B, -1, H * W)
        attn = F.softmax(torch.bmm(q, k), dim=-1)
        return self.gamma * torch.bmm(v, attn.permute(0, 2, 1)).view(B, C, H, W) + x

class GeneratorBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, 3, padding=1)
        self.adain = AdaIN(out_c, W_DIM)
        self.noise = NoiseInjection(out_c)
        self.act = nn.LeakyReLU(0.2)
    def forward(self, x, w):
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        return self.act(self.noise(self.adain(self.conv(x), w)))

class AdvancedGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.mapping = MappingNetwork()
        self.constant = nn.Parameter(torch.randn(1, 512, 4, 4))
        self.b1 = GeneratorBlock(512, 256)
        self.b2 = GeneratorBlock(256, 128)
        self.b3 = GeneratorBlock(128, 64)
        self.attn = SelfAttention(64)
        self.b4 = GeneratorBlock(64, 32)
        self.to_gray = nn.Conv2d(32, 1, 1)

    def forward(self, z, y):
        w = self.mapping(z, y)
        x = self.constant.expand(z.size(0), -1, -1, -1)

        x = self.b1(x, w)
        x = self.b2(x, w)
        x = self.b3(x, w)
        x = self.attn(x)
        x = self.b4(x, w)

        return torch.tanh(self.to_gray(x))

# ==========================================
# 4. LOAD WEIGHTS & GENERATE
# ==========================================
print(f"Building Neural Network on {DEVICE}...")
demo_net = AdvancedGenerator().to(DEVICE)

model_path = '/content/drive/MyDrive/cgan_pretrained.pth'

if not os.path.exists(model_path):
    print(f"ERROR: Could not find model at {model_path}. Did you successfully train and save it?")
else:
    print("Loading Pre-trained Weights from Google Drive...")
    demo_net.load_state_dict(torch.load(model_path, map_location=DEVICE))
    demo_net.eval()
    print("Model Ready! Synthesizing New Diagnoses...\n")

    # Generate 1 image for each of the 5 classes
    class_names = ["Normal", "Pneumonia", "Effusion", "Nodule", "Mass"]
    labels = torch.tensor([0, 1, 2, 3, 4], device=DEVICE)
    z = torch.randn(5, Z_DIM, device=DEVICE)

    with torch.no_grad():
        generated_imgs = demo_net(z, labels).cpu().numpy()

    # Plot them beautifully
    fig, axes = plt.subplots(1, 5, figsize=(15, 3))
    for i, ax in enumerate(axes):
        img = generated_imgs[i].squeeze()
        # Rescale from [-1, 1] back to [0, 1] for matplotlib
        img = (img + 1.0) / 2.0
        ax.imshow(img, cmap='bone') # 'bone' colormap mimics clinical X-rays
        ax.set_title(f"{class_names[i]}", fontsize=12, fontweight='bold')
        ax.axis('off')

    plt.tight_layout()
    plt.show()

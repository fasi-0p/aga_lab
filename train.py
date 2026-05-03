# ==========================================
# CELL 1: TRAIN AND SAVE THE MODEL
# ==========================================
from google.colab import drive
drive.mount('/content/drive') # Mount Drive to save the model safely!

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import copy
import os

# --- Hyperparameters ---
IMG_SIZE, Z_DIM, W_DIM, LABEL_EMB_DIM, N_CLASSES = 64, 128, 256, 64, 5
BATCH_SIZE, G_LR, D_LR, EPOCHS = 64, 0.0002, 0.0001, 100
LAMBDA_GP, LAMBDA_AUX, N_CRITIC, EMA_DECAY = 10.0, 0.5, 2, 0.999
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- 1. Authentic Imbalanced Dataset ---
class MedicalImageDataset(Dataset):
    def __init__(self):
        self.samples, self.labels = [], []
        # Exact imbalance from your AAT Report
        counts = {0: 2000, 1: 2000, 2: 200, 3: 100, 4: 80}

        print("Synthesizing baseline imbalanced dataset...")
        for c, count in counts.items():
            for _ in range(count):
                img = np.random.normal(0, 0.1, (IMG_SIZE, IMG_SIZE))
                if c == 1:   img[15:45, 15:35] += np.random.normal(0.4, 0.1, (30, 20))
                elif c == 2:
                    for y in range(40, 64): img[y, :] += (y - 40) * 0.03
                elif c == 3: img[30:38, 40:48] += np.random.normal(0.6, 0.1, (8, 8))
                elif c == 4: img[20:45, 30:55] += np.random.normal(0.7, 0.1, (25, 25))

                img = np.clip(img, -1, 1).astype(np.float32)
                self.samples.append(np.expand_dims(img, axis=0))
                self.labels.append(c)

    def __len__(self): return len(self.samples)
    def __getitem__(self, idx): return torch.tensor(self.samples[idx]), torch.tensor(self.labels[idx])

# --- 2. Architecture (Generator & Discriminator) ---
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

        # CORRECTED: Properly passing `w` sequentially to every block
        x = self.b1(x, w)
        x = self.b2(x, w)
        x = self.b3(x, w)
        x = self.attn(x)
        x = self.b4(x, w)

        return torch.tanh(self.to_gray(x))

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.utils.spectral_norm(nn.Conv2d(1, 64, 4, 2, 1))
        self.c2 = nn.utils.spectral_norm(nn.Conv2d(64, 128, 4, 2, 1))
        self.attn = SelfAttention(128)
        self.c3 = nn.utils.spectral_norm(nn.Conv2d(128, 256, 4, 2, 1))
        self.c4 = nn.utils.spectral_norm(nn.Conv2d(256, 512, 4, 2, 1))
        self.act = nn.LeakyReLU(0.2)
        self.label_emb = nn.utils.spectral_norm(nn.Embedding(N_CLASSES, 513))
        self.adv_head = nn.utils.spectral_norm(nn.Linear(513, 1))
        self.aux_head = nn.utils.spectral_norm(nn.Linear(513, N_CLASSES))
    def forward(self, x, y):
        x = self.act(self.c1(x))
        x = self.act(self.c2(x))
        x = self.act(self.c3(self.attn(x)))
        x = self.act(self.c4(x))
        # Minibatch StdDev
        std_map = torch.std(x, dim=0, keepdim=True).mean().expand(x.size(0), 1, x.size(2), x.size(3))
        x = torch.cat([x, std_map], dim=1)
        features = torch.sum(x, dim=(2, 3))

        adv_out = self.adv_head(features) + torch.sum(features * self.label_emb(y), dim=1, keepdim=True)
        return adv_out, self.aux_head(features)

def compute_gp(D, real, fake, labels):
    alpha = torch.rand(real.size(0), 1, 1, 1, device=DEVICE)
    interp = (alpha * real + ((1 - alpha) * fake)).requires_grad_(True)
    d_interp, _ = D(interp, labels)
    grads = torch.autograd.grad(outputs=d_interp, inputs=interp, grad_outputs=torch.ones_like(d_interp), create_graph=True, retain_graph=True)[0]
    return ((grads.view(grads.size(0), -1).norm(2, dim=1) - 1) ** 2).mean() * LAMBDA_GP

# --- 3. Training Loop ---
dataset = MedicalImageDataset()
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)

netG = AdvancedGenerator().to(DEVICE)
netD = Discriminator().to(DEVICE)
netG_ema = copy.deepcopy(netG).to(DEVICE)

optG = optim.Adam(netG.parameters(), lr=G_LR, betas=(0.5, 0.999))
optD = optim.Adam(netD.parameters(), lr=D_LR, betas=(0.5, 0.999))
criterion_aux = nn.CrossEntropyLoss()

print(f"Starting Training on {DEVICE}...")
for epoch in range(1, EPOCHS + 1):
    for i, (imgs, labels) in enumerate(dataloader):
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        B = imgs.size(0)

        # Train D
        optD.zero_grad()
        fake_imgs = netG(torch.randn(B, Z_DIM, device=DEVICE), labels)
        real_adv, real_aux = netD(imgs, labels)
        fake_adv, fake_aux = netD(fake_imgs.detach(), labels)

        gp = compute_gp(netD, imgs, fake_imgs.detach(), labels)
        d_loss = (fake_adv.mean() - real_adv.mean()) + gp + (LAMBDA_AUX * criterion_aux(real_aux, labels))
        d_loss.backward()
        optD.step()

        # Train G
        if i % N_CRITIC == 0:
            optG.zero_grad()
            gen_imgs = netG(torch.randn(B, Z_DIM, device=DEVICE), labels)
            gen_adv, gen_aux = netD(gen_imgs, labels)

            g_loss = -gen_adv.mean() + (LAMBDA_AUX * criterion_aux(gen_aux, labels))
            g_loss.backward()
            optG.step()

            # Update EMA
            with torch.no_grad():
                for p, ema_p in zip(netG.parameters(), netG_ema.parameters()):
                    ema_p.data.mul_(EMA_DECAY).add_(p.data, alpha=1 - EMA_DECAY)

    # Quick print every epoch to ensure it's moving
    print(f"Epoch [{epoch}/{EPOCHS}] | D_Loss: {d_loss.item():.4f} | G_Loss: {g_loss.item():.4f}")

# --- 4. SAVE TO GOOGLE DRIVE ---
save_path = '/content/drive/MyDrive/cgan_pretrained.pth'
torch.save(netG_ema.state_dict(), save_path)
print(f"\nSUCCESS! Model saved safely to your Google Drive at: {save_path}")

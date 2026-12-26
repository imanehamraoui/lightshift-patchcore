# Etape 5 : caracteristiques layer2 + layer3 de WideResNet-50 (pre-entraine, gele)
import os

import torch
import torch.nn.functional as F
import torchvision
from torchvision import transforms as T

device = "cuda" if torch.cuda.is_available() else "cpu"

# reseau pre-entraine sur ImageNet, utilise sans le modifier
# LIGHTSHIFT_SANS_POIDS=1 : reseau non entraine, seulement pour tester le code sans
# telechargement (tests hors ligne). Par defaut : poids ImageNet, comme dans toutes les experiences.
_poids = None if os.environ.get("LIGHTSHIFT_SANS_POIDS") == "1" else "DEFAULT"
net = torchvision.models.wide_resnet50_2(weights=_poids).to(device).eval()

# redimensionnement et normalisation attendus par le reseau
tf = T.Compose([
    T.Resize(256),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


@torch.no_grad()
def extraire(x):
    # x : lot d'images [B, 3, 224, 224] -> sorties de layer2 et layer3
    x = x.to(device)
    f = net.conv1(x)
    f = net.bn1(f)
    f = net.relu(f)
    f = net.maxpool(f)
    f = net.layer1(f)
    f2 = net.layer2(f)
    f3 = net.layer3(f2)
    return f2, f3


@torch.no_grad()
def features_patchs(x):
    # une description par patch : [B, 1536, 28, 28]
    f2, f3 = extraire(x)
    f2 = F.avg_pool2d(f2, 3, stride=1, padding=1)  # moyenne avec les voisins
    f3 = F.avg_pool2d(f3, 3, stride=1, padding=1)
    f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
    return torch.cat([f2, f3], dim=1)
# Configuration commune des tests.
# - rend le dossier src/ importable
# - remplace le module "features" (qui telecharge WideResNet-50, ~270 Mo) par une
#   version factice tres legere : les tests verifient la logique (alignement, coreset,
#   decoupage, seuil...), pas le reseau pre-entraine.
import os
import sys
import types

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RACINE, "src"))

try:
    import torch

    faux = types.ModuleType("features")
    faux.device = "cpu"

    def _tf(img):
        # image PIL -> petit tenseur [3, 8, 8]
        import numpy as np
        x = np.asarray(img.convert("RGB").resize((8, 8)), dtype="float32") / 255.0
        return torch.from_numpy(x).permute(2, 0, 1)

    def _extraire(x):
        # deux "couches" factices : [B, 4, 4, 4] et [B, 6, 2, 2]
        f2 = torch.nn.functional.avg_pool2d(x, 2).repeat(1, 2, 1, 1)[:, :4]
        f3 = torch.nn.functional.avg_pool2d(x, 4).repeat(1, 2, 1, 1)
        return f2, f3

    def _features_patchs(x):
        f2, f3 = _extraire(x)
        f3 = torch.nn.functional.interpolate(f3, size=f2.shape[-2:], mode="nearest")
        return torch.cat([f2, f3], dim=1)

    faux.tf = _tf
    faux.extraire = _extraire
    faux.features_patchs = _features_patchs
    sys.modules["features"] = faux
except ImportError:      # sans torch, seuls les tests sans torch tournent
    pass

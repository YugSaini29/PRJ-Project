import torch
import torch.nn as nn
from torchvision.models.video import r2plus1d_18, R2Plus1D_18_Weights, r3d_18, R3D_18_Weights
from typing import Optional

class SurveillanceActionClassifier(nn.Module):
    """
    Spatiotemporal Action Recognition Model for CCTV Surveillance.
    Classifies video clips into:
      0: Normal
      1: Violence (Physical Altercation)
      2: Weaponized Violence
    """
    def __init__(
        self,
        num_classes: int = 3,
        backbone: str = "r2plus1d_18",
        pretrained: bool = True,
        dropout: float = 0.5
    ):
        super().__init__()
        self.num_classes = num_classes
        self.backbone_name = backbone
        
        if backbone == "r2plus1d_18":
            weights = R2Plus1D_18_Weights.DEFAULT if pretrained else None
            self.model = r2plus1d_18(weights=weights)
            in_features = self.model.fc.in_features
            self.model.fc = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(in_features, num_classes)
            )
        elif backbone == "r3d_18":
            weights = R3D_18_Weights.DEFAULT if pretrained else None
            self.model = r3d_18(weights=weights)
            in_features = self.model.fc.in_features
            self.model.fc = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(in_features, num_classes)
            )
        else:
            raise ValueError(f"Unsupported backbone: {backbone}. Choose 'r2plus1d_18' or 'r3d_18'.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input shape: (B, C, T, H, W)
        Output shape: (B, num_classes) logits
        """
        return self.model(x)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns softmax probabilities of shape (B, num_classes)
        """
        logits = self.forward(x)
        return torch.softmax(logits, dim=-1)

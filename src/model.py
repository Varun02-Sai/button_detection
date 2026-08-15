"""
ButtonClassifier — Hybrid CNN + Geometric Feature model.

Architecture:
    - ResNet18 backbone (pretrained on ImageNet) for visual features
    - Handcrafted geometric features (circularity, solidity, edge smoothness)
    - Fusion layer combines both feature types
    - Two-head design: CNN features capture texture/detail,
      geometric features capture shape/structure

This hybrid approach is more robust than pure CNN because:
1. Geometric features are background-invariant by design
2. Even if CNN fails on unusual backgrounds, shape features can save it
3. Shape features directly encode what makes a button defective
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights

from config import NUM_CLASSES, FREEZE_UNTIL_LAYER, DEVICE, BEST_MODEL_PATH


class GeM(nn.Module):
    """
    Generalized Mean Pooling.
    More robust than simple average pooling — better at capturing
    discriminative features from feature maps.
    """

    def __init__(self, p=3.0, eps=1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x):
        return x.clamp(min=self.eps).pow(self.p).mean(dim=[-2, -1]).pow(1.0 / self.p)


class ButtonClassifier(nn.Module):
    """
    Hybrid ResNet18 + Geometric Features classifier.

    Visual pipeline: ResNet18 -> GeM pooling -> 512-dim features
    Geometric pipeline: 5 handcrafted features -> 32-dim embedding
    Fusion: Concatenate (512 + 32 = 544) -> Classifier head
    """

    def __init__(self, num_classes: int = NUM_CLASSES, pretrained: bool = True,
                 num_geo_features: int = 5):
        super().__init__()

        # ── Visual backbone (ResNet18) ──
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet18(weights=weights)

        # Extract feature dimensions
        in_features = backbone.fc.in_features  # 512

        # Replace avgpool with GeM and remove FC
        self.backbone_features = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
            backbone.layer4,
        )
        self.gem_pool = GeM(p=3.0)

        # Freeze early layers
        children = list(self.backbone_features.children())
        for i, child in enumerate(children):
            if i < FREEZE_UNTIL_LAYER:
                for param in child.parameters():
                    param.requires_grad = False

        # ── Geometric feature embedding ──
        self.geo_embedding = nn.Sequential(
            nn.Linear(num_geo_features, 32),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(32),
        )

        # ── Fusion classifier head ──
        fusion_dim = in_features + 32  # 512 + 32 = 544

        self.classifier = nn.Sequential(
            nn.BatchNorm1d(fusion_dim),
            nn.Dropout(p=0.4),
            nn.Linear(fusion_dim, 256),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(256),
            nn.Dropout(p=0.3),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor,
                geo_features: torch.Tensor = None) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Image tensor (B, 3, 224, 224)
            geo_features: Geometric features tensor (B, 5). Optional.

        Returns:
            Logits (B, num_classes)
        """
        # Visual features
        visual = self.backbone_features(x)
        visual = self.gem_pool(visual)  # (B, 512)

        if geo_features is not None:
            # Geometric features
            geo = self.geo_embedding(geo_features)  # (B, 32)
            # Fusion
            fused = torch.cat([visual, geo], dim=1)  # (B, 544)
        else:
            # If no geo features, pad with zeros
            batch_size = visual.size(0)
            padding = torch.zeros(batch_size, 32, device=visual.device)
            fused = torch.cat([visual, padding], dim=1)

        logits = self.classifier(fused)
        return logits

    def get_trainable_params(self):
        """Returns parameters that require gradient."""
        return [p for p in self.parameters() if p.requires_grad]

    def count_parameters(self):
        """Returns (total, trainable) parameter counts."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable


def load_trained_model(model_path: str = BEST_MODEL_PATH,
                       device=DEVICE) -> ButtonClassifier:
    """
    Loads a trained ButtonClassifier from disk.
    """
    import os
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found at {model_path}. "
            f"Run 'python -m src.train' first."
        )

    model = ButtonClassifier(pretrained=False)
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model

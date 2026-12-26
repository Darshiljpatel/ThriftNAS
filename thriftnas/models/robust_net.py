"""Two classifiers sharing the archived lambda=0.01 ThriftNAS backbone."""

from pathlib import Path

import torch
from torch import nn

from .genotypes import load_genotype
from .retrain_net import build_network


ROOT = Path(__file__).resolve().parents[2]
GENOTYPE = ROOT / "results/search_lam0.01/genotype.json"
WEIGHTS = ROOT / "results/retrain_lam0.01/model_weights.pt"


class RobustNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = build_network(36, 10, 8, load_genotype(GENOTYPE))
        self.presence_head = nn.Linear(self.backbone.classifier.in_features, 10)

    def forward(self, x):
        features = self.backbone.forward_features(x)
        return self.presence_head(features), self.backbone.classifier(features)


def initialize(seed=42):
    """Create the shared starting model once, without touching optimizer state."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = RobustNet()
    model.backbone.load_state_dict(
        torch.load(WEIGHTS, map_location="cpu", weights_only=True), strict=True
    )
    return model.eval()


def load_robust_model(path, device="cpu"):
    """Load initial weights, an epoch checkpoint or a phase snapshot strictly."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = RobustNet()
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return model.to(device).eval()

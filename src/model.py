import torch
import torch.nn as nn
from torchvision import models

NUM_CLASSES = 3  # GALAXY, STAR, QSO


def build_model() -> nn.Module:
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)

    # freeze early layers, fine-tune the rest
    for name, param in model.named_parameters():
        if any(name.startswith(prefix) for prefix in ("conv1", "bn1", "layer1", "layer2")):
            param.requires_grad = False

    model.fc = nn.Sequential(
        nn.Dropout(p=0.4),
        nn.Linear(model.fc.in_features, NUM_CLASSES),
    )

    return model


if __name__ == "__main__":
    model = build_model()

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable

    print(f"Total params:     {total:,}")
    print(f"Trainable params: {trainable:,}")
    print(f"Frozen params:    {frozen:,}")
    print(f"Output classes:   {NUM_CLASSES} (GALAXY, STAR, QSO)")

"""MobileNetV2 adapted to one-channel CBCT slices."""

from metrics import EarlyStopping


def build_cbct_mobilenet_v2(num_classes, pretrained=True, dropout=0.5, hidden_dim=512,
                            first_conv="mean"):
    """Build MobileNetV2 with a one-channel input and a two-layer head.

    first_conv sets how the new input layer starts when pretrained=True:
    - "mean" averages the pretrained RGB filters.
    - "random" uses a fresh layer. The run in results/training_history.csv used this.
    """
    import torch
    from torch import nn
    from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

    if first_conv not in ("mean", "random"):
        raise ValueError("first_conv must be 'mean' or 'random'")

    model = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT if pretrained else None)

    old = model.features[0][0]
    new = nn.Conv2d(1, old.out_channels, old.kernel_size, old.stride, old.padding,
                    bias=old.bias is not None)
    if pretrained and first_conv == "mean":
        with torch.no_grad():
            new.weight.copy_(old.weight.mean(dim=1, keepdim=True))
    model.features[0][0] = new

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(in_features, hidden_dim),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, num_classes),
    )
    return model


def build_training_components(model, lr=1e-5, weight_decay=1e-4, pos_weight=1.5):
    """Return (loss_fn, optimizer, scheduler, early_stopping)."""
    import torch

    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(pos_weight)))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=3, factor=0.5)
    return loss_fn, optimizer, scheduler, EarlyStopping(patience=7, min_delta=0.001)


def save_checkpoint(model, path):
    import torch

    torch.save(model.state_dict(), path)


def load_checkpoint(model, path, device="cpu"):
    """Load weights only, so a checkpoint file cannot run code."""
    import torch

    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model

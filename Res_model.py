
import torch
import torch.nn as nn

from torchvision.models import (
    resnet50,
    ResNet50_Weights
)


# Configuration
NUM_CLASSES = 2


# Initialize pretrained ResNet-50
def create_model():

    weights = ResNet50_Weights.IMAGENET1K_V2

    model = resnet50(weights=weights)

    # Get the input size of the original FC layer
    in_features = model.fc.in_features

    # Replace the original 1000-class classifier
    model.fc = nn.Linear(
        in_features,
        NUM_CLASSES
    )

    # Enable full fine-tuning
    for param in model.parameters():

        param.requires_grad = True

    return model

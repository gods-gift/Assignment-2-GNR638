import timm
import torch.nn as nn

def create_model(name, num_classes):

    model = timm.create_model(
        name,
        pretrained=True,
        num_classes=num_classes
    )

    return model

import torch
import torchvision.models as models


def load_network(network_name):

    if network_name == "ResNet-18":
        model = models.resnet18(
            weights=models.ResNet18_Weights.DEFAULT
        )
        model = torch.nn.Sequential(
            *list(model.children())[:-1]
        )

    elif network_name == "ResNet-50":
        model = models.resnet50(
            weights=models.ResNet50_Weights.DEFAULT
        )
        model = torch.nn.Sequential(
            *list(model.children())[:-1]
        )

    elif network_name == "VGG-16":
        vgg = models.vgg16(
            weights=models.VGG16_Weights.DEFAULT
        )
        model = torch.nn.Sequential(
            vgg.features,
            torch.nn.AdaptiveAvgPool2d((1, 1))
        )

    elif network_name == "SqueezeNet":
        squeezenet = models.squeezenet1_0(
            weights=models.SqueezeNet1_0_Weights.DEFAULT
        )
        model = torch.nn.Sequential(
            squeezenet.features,
            torch.nn.AdaptiveAvgPool2d((1, 1))
        )

    else:
        raise ValueError(f"Unknown network: {network_name}")

    model.eval()
    print(f"{network_name} loaded successfully!")

    return model

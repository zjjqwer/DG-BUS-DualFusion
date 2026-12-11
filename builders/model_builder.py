def build_model(model_name, num_classes=2):
    """Build the proposed FDF+MCAF network or one of the 8 benchmark baselines."""
    if model_name in ("UNet", "Proposed", "DG_DualFusion"):
        from model.UNet import UNet
        return UNet(classes=num_classes)
    elif model_name == "UNet_Baseline":
        from model.UNet1 import UNet as UNetBaseline
        return UNetBaseline(classes=num_classes)
    elif model_name == "UnetPlusPlus":
        from model.UnetPlusPlus import UnetPlusPlus
        return UnetPlusPlus(classes=num_classes)
    elif model_name == "AttUNet":
        from model.AttUNet import AttUNet
        return AttUNet(classes=num_classes)
    elif model_name == "UNext":
        from model.UNeXt.archs import UNext
        return UNext(classes=num_classes)
    elif model_name == "SegNet":
        from model.SegNet import SegNet
        return SegNet(classes=num_classes)
    elif model_name == "ContextNet":
        from model.ContextNet import ContextNet
        return ContextNet(classes=num_classes)
    elif model_name == "DeepLab":
        from model.DeeplabV3.deeplab import DeepLab
        return DeepLab(classes=num_classes)
    elif model_name == "ENet":
        from model.ENet import ENet
        return ENet(classes=num_classes)
    else:
        raise NotImplementedError(
            f"Unsupported model '{model_name}'. Choose from: "
            "UNet (Proposed), UNet_Baseline, UnetPlusPlus, AttUNet, "
            "UNext, SegNet, ContextNet, DeepLab, ENet."
        )

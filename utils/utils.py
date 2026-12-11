import os
import random
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from utils.colorize_mask import camvid_colorize_mask


def __init_weight(feature, conv_init, norm_layer, bn_eps, bn_momentum, **kwargs):
    for _, m in feature.named_modules():
        if isinstance(m, (nn.Conv2d, nn.Conv3d)):
            conv_init(m.weight, **kwargs)
        elif isinstance(m, norm_layer):
            m.eps = bn_eps
            m.momentum = bn_momentum
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)


def init_weight(module_list, conv_init, norm_layer, bn_eps, bn_momentum, **kwargs):
    if isinstance(module_list, list):
        for feature in module_list:
            __init_weight(feature, conv_init, norm_layer, bn_eps, bn_momentum, **kwargs)
    else:
        __init_weight(module_list, conv_init, norm_layer, bn_eps, bn_momentum, **kwargs)


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def save_predict(output, gt, img_name, dataset, save_path,
                 output_grey=False, output_color=True, gt_color=False):
    """Save predicted segmentation mask and optional ground-truth visualization."""
    os.makedirs(save_path, exist_ok=True)
    safe_name = os.path.basename(img_name)

    if output_grey:
        grey_img = Image.fromarray((output.astype(np.uint8) * 255) if output.max() <= 1 else output.astype(np.uint8))
        grey_img.save(os.path.join(save_path, safe_name + '.png'))

    if output_color:
        color_img = camvid_colorize_mask(output)
        color_img.save(os.path.join(save_path, safe_name + '_color.png'))

    if gt_color:
        gt_img = camvid_colorize_mask(gt)
        gt_img.save(os.path.join(save_path, safe_name + '_gt.png'))


def netParams(model):
    """Compute total number of parameters in a PyTorch model."""
    total_parameters = 0
    for parameter in model.parameters():
        p = 1
        for dim in parameter.size():
            p *= dim
        total_parameters += p
    return total_parameters

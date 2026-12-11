import os
import time
from argparse import ArgumentParser

import numpy as np
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn

from builders.dataset_builder import build_dataset_test
from builders.model_builder import build_model
from utils.convert_state import convert_state_dict
from utils.metric.metric import get_iou
from utils.utils import init_weight, save_predict


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    if v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    raise ValueError(f"Invalid boolean value: {v}")


def parse_args():
    parser = ArgumentParser(
        description='Domain-Generalized Breast Ultrasound Lesion Segmentation (Evaluation)'
    )
    parser.add_argument(
        '--model', type=str, default='UNet',
        help='Model name: UNet (Proposed FDF+MCAF), UNet_Baseline, UnetPlusPlus, '
             'AttUNet, UNext, SegNet, ContextNet, DeepLab, ENet'
    )
    parser.add_argument('--dataset', type=str, default='BUSI_1',
                        help='Target test dataset folder name under --data_root')
    parser.add_argument('--data_root', type=str, default='./dataset',
                        help='Root directory containing dataset subfolders')
    parser.add_argument('--classes', type=int, default=2,
                        help='Number of segmentation classes (default: 2)')
    parser.add_argument('--num_workers', type=int, default=1,
                        help='Number of DataLoader workers')
    parser.add_argument('--input_size', type=str, default='512,512',
                        help='Input spatial resolution H,W (default: 512,512)')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to trained model checkpoint (.pth)')
    parser.add_argument('--save_seg_dir', type=str, default='./predictions',
                        help='Directory to save predicted masks when --save is enabled')
    parser.add_argument('--best', action='store_true',
                        help='Evaluate the last 10 checkpoints and report the best mIoU')
    parser.add_argument('--save', action='store_true',
                        help='Save predicted segmentation masks as images')
    parser.add_argument('--cuda', type=str2bool, default=True,
                        help='Use CUDA GPU if available')
    parser.add_argument('--gpus', type=str, default='0',
                        help='CUDA_VISIBLE_DEVICES id(s)')
    return parser.parse_args()


def calculate_dice_coefficient(datas, class_id):
    dices = 0.0
    for gt, prediction in datas:
        intersection = np.sum((gt == class_id) & (prediction == class_id))
        total_gt = np.sum(gt == class_id)
        total_pred = np.sum(prediction == class_id)
        dice = (2.0 * intersection) / (total_gt + total_pred + 1e-6)
        dices += dice
    return dices / max(len(datas), 1)


def calculate_metrics(datas, class_id):
    precision = 0.0
    recall = 0.0
    for gt, prediction in datas:
        tp = np.sum((gt == class_id) & (prediction == class_id))
        fp = np.sum((gt != class_id) & (prediction == class_id))
        fn = np.sum((gt == class_id) & (prediction != class_id))
        precision += tp / (tp + fp + 1e-6)
        recall += tp / (tp + fn + 1e-6)
    n = max(len(datas), 1)
    return precision / n, recall / n


def _load_weights(model, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint['model'] if isinstance(checkpoint, dict) and 'model' in checkpoint else checkpoint
    try:
        model.load_state_dict(state_dict)
    except RuntimeError:
        model.load_state_dict(convert_state_dict(state_dict))


def evaluate(args, test_loader, model, device):
    model.eval()
    data_list = []

    for images, labels, _, name in test_loader:
        with torch.no_grad():
            output = model(images.to(device))

        output = output.cpu().data[0].numpy()
        gt = np.asarray(labels[0].numpy(), dtype=np.uint8)
        output = output.transpose(1, 2, 0)
        output = np.asarray(np.argmax(output, axis=2), dtype=np.uint8)
        data_list.append([gt.flatten(), output.flatten()])

        if args.save:
            save_predict(
                output, gt, name[0], args.dataset, args.save_seg_dir,
                output_grey=False, output_color=True, gt_color=True
            )

    mean_iou, per_class_iu = get_iou(data_list, args.classes)
    dice_values = [calculate_dice_coefficient(data_list, c) for c in range(args.classes)]
    mean_dice = sum(dice_values) / len(dice_values)

    precision_values, recall_values = [], []
    for c in range(args.classes):
        prec, rec = calculate_metrics(data_list, c)
        precision_values.append(prec)
        recall_values.append(rec)
    mean_precision = sum(precision_values) / len(precision_values)
    mean_recall = sum(recall_values) / len(recall_values)

    print(f"Overall Dice:      {mean_dice * 100:.2f}%")
    print(f"Overall Recall:    {mean_recall * 100:.2f}%")
    print(f"Overall Precision: {mean_precision * 100:.2f}%")
    print(f"Overall Jaccard:   {mean_iou * 100:.2f}%")
    print(f"Per-class IoU:     {per_class_iu}")

    return mean_iou, per_class_iu, mean_dice, mean_recall, mean_precision


def test_model(args):
    print(args)
    h, w = map(int, args.input_size.split(','))
    input_size = (h, w)

    use_cuda = args.cuda and torch.cuda.is_available()
    device = torch.device('cuda' if use_cuda else 'cpu')
    if use_cuda:
        print(f"=====> Using GPU id: '{args.gpus}'")
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpus
        cudnn.benchmark = True
    else:
        print("=====> Using CPU")

    model = build_model(args.model, num_classes=args.classes)
    init_weight(model, nn.init.kaiming_normal_, nn.BatchNorm2d, 1e-3, 0.1, mode='fan_in')
    model = model.to(device)

    if args.save:
        os.makedirs(args.save_seg_dir, exist_ok=True)

    _, test_loader = build_dataset_test(
        args.dataset,
        num_workers=args.num_workers,
        input_size=input_size,
        data_root=args.data_root,
        num_classes=args.classes,
    )

    if not os.path.isfile(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: '{args.checkpoint}'")

    if not args.best:
        print(f"=====> Loading checkpoint '{args.checkpoint}'")
        _load_weights(model, args.checkpoint, device)
        print("=====> Beginning evaluation, samples:", len(test_loader))
        miou_val, per_class_iu, mean_dice, mean_recall, mean_precision = evaluate(
            args, test_loader, model, device
        )
        model_stem = os.path.splitext(os.path.basename(args.checkpoint))[0]
        log_name = f"test_{args.dataset}_{model_stem}.txt"
    else:
        dirname, basename = os.path.split(args.checkpoint)
        epoch = int(os.path.splitext(basename)[0].split('_')[1])
        miou_list, per_class_list, dice_list, recall_list, prec_list = [], [], [], [], []
        for ep in range(epoch - 9, epoch + 1):
            ckpt_path = os.path.join(dirname, f"model_{ep}.pth")
            print(f"=====> Evaluating {ckpt_path}")
            _load_weights(model, ckpt_path, device)
            miou_0, per_cls_0, dice_0, rec_0, prec_0 = evaluate(args, test_loader, model, device)
            miou_list.append(miou_0)
            per_class_list.append(per_cls_0)
            dice_list.append(dice_0)
            recall_list.append(rec_0)
            prec_list.append(prec_0)

        best_idx = int(np.argmax(miou_list))
        best_epoch = list(range(epoch - 9, epoch + 1))[best_idx]
        miou_val = miou_list[best_idx]
        per_class_iu = per_class_list[best_idx]
        mean_dice = dice_list[best_idx]
        mean_recall = recall_list[best_idx]
        mean_precision = prec_list[best_idx]
        print(f"Best epoch among last 10: {best_epoch} (mIoU = {miou_val * 100:.2f}%)")
        log_name = f"test_{args.dataset}_best{best_epoch}.txt"

    log_dir = os.path.dirname(args.checkpoint) or '.'
    log_file_loc = os.path.join(log_dir, log_name)
    with open(log_file_loc, 'w') as logger:
        logger.write(f"Dice: {mean_dice:.4f}\n")
        logger.write(f"Recall: {mean_recall:.4f}\n")
        logger.write(f"Precision: {mean_precision:.4f}\n")
        logger.write(f"Mean IoU (Jaccard): {miou_val:.4f}\n")
        logger.write("Per class IoU: " + "\t".join(f"{v:.4f}" for v in per_class_iu) + "\n")
    print(f"Saved evaluation summary to: {log_file_loc}")


if __name__ == '__main__':
    args = parse_args()
    args.save_seg_dir = os.path.join(args.save_seg_dir, args.dataset, args.model)
    test_model(args)

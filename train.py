import math
import os
import sys
import time
import timeit
from argparse import ArgumentParser

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
from torch import optim

from builders.dataset_builder import build_dataset_train
from builders.model_builder import build_model
from utils.losses.loss import CrossEntropyLoss2d
from utils.metric.metric import get_iou
from utils.optim import AdamW, RAdam, Ranger
from utils.scheduler.lr_scheduler import WarmupPolyLR
from utils.utils import init_weight, netParams, setup_seed

sys.setrecursionlimit(1000000)

GLOBAL_SEED = 1234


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
        description='Domain-Generalized Breast Ultrasound Lesion Segmentation (Training)'
    )
    # Model and dataset
    parser.add_argument(
        '--model', type=str, default='UNet',
        help='Model name: UNet (Proposed FDF+MCAF), UNet_Baseline, UnetPlusPlus, '
             'AttUNet, UNext, SegNet, ContextNet, DeepLab, ENet'
    )
    parser.add_argument('--dataset', type=str, default='BUSI_1',
                        help='Dataset folder name under --data_root (e.g., BUSI, BUSI_1..5, Breast_1..5)')
    parser.add_argument('--data_root', type=str, default='./dataset',
                        help='Root directory containing dataset subfolders')
    parser.add_argument('--input_size', type=str, default='512,512',
                        help='Input spatial resolution H,W (default: 512,512)')
    parser.add_argument('--num_workers', type=int, default=0,
                        help='Number of DataLoader worker processes')
    parser.add_argument('--classes', type=int, default=2,
                        help='Number of segmentation classes (default: 2 for background/lesion)')
    parser.add_argument('--train_type', type=str, default='train',
                        help='Split name used for training (default: train)')

    # Training hyperparameters
    parser.add_argument('--max_epochs', type=int, default=350, help='Total training epochs')
    parser.add_argument('--random_mirror', type=str2bool, default=True,
                        help='Apply random horizontal flipping')
    parser.add_argument('--random_scale', type=str2bool, default=True,
                        help='Apply random scaling augmentation')
    parser.add_argument('--lr', type=float, default=5e-5, help='Initial learning rate')
    parser.add_argument('--batch_size', type=int, default=4, help='Mini-batch size')
    parser.add_argument('--optim', type=str.lower, default='adam',
                        choices=['sgd', 'adam', 'adamw', 'radam', 'ranger'],
                        help='Optimizer choice (default: adam)')
    parser.add_argument('--lr_schedule', type=str, default='poly',
                        choices=['poly', 'warmpoly'], help='Learning rate schedule')
    parser.add_argument('--poly_exp', type=float, default=0.9, help='Polynomial LR decay exponent')
    parser.add_argument('--warmup_iters', type=int, default=500, help='Warmup iterations for warmpoly')

    # Device setting
    parser.add_argument('--cuda', type=str2bool, default=True, help='Use CUDA GPU if available')
    parser.add_argument('--gpus', type=str, default='0', help='CUDA_VISIBLE_DEVICES id(s)')

    # Checkpoints and logs
    parser.add_argument('--resume', type=str, default='',
                        help='Optional checkpoint path to resume training')
    parser.add_argument('--savedir', type=str, default='./checkpoints',
                        help='Directory to save checkpoints and logs')
    parser.add_argument('--logFile', type=str, default='log.txt',
                        help='Filename for training and validation logs')
    parser.add_argument('--save_every', type=int, default=50,
                        help='Save checkpoints every N epochs (plus final epoch); set 1 to save every epoch')
    return parser.parse_args()


def train_model(args):
    h, w = map(int, args.input_size.split(','))
    input_size = (h, w)
    print(f"=====> Input size: {input_size}")
    print(args)

    use_cuda = args.cuda and torch.cuda.is_available()
    device = torch.device('cuda' if use_cuda else 'cpu')
    if use_cuda:
        print(f"=====> Using GPU id: '{args.gpus}'")
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpus
    else:
        print("=====> Using CPU")

    setup_seed(GLOBAL_SEED)
    print("=====> Set global seed:", GLOBAL_SEED)

    cudnn.enabled = True
    print(f"=====> Building model: {args.model}")
    model = build_model(args.model, num_classes=args.classes)
    init_weight(model, nn.init.kaiming_normal_, nn.BatchNorm2d, 1e-3, 0.1, mode='fan_in')

    total_parameters = netParams(model)
    print(f"Total parameters: {total_parameters} ==> {total_parameters / 1e6:.2f} M")

    datas, train_loader, val_loader = build_dataset_train(
        args.dataset,
        input_size,
        args.batch_size,
        args.train_type,
        args.random_scale,
        args.random_mirror,
        args.num_workers,
        data_root=args.data_root,
        num_classes=args.classes,
    )

    args.per_iter = len(train_loader)
    args.max_iter = args.max_epochs * args.per_iter

    print("=====> Dataset statistics")
    print("classWeights:", datas['classWeights'])
    print("mean and std:", datas['mean'], datas['std'])

    weight = torch.from_numpy(datas['classWeights'])
    criteria = CrossEntropyLoss2d(weight=weight).to(device)

    if use_cuda:
        if torch.cuda.device_count() > 1:
            args.gpu_nums = torch.cuda.device_count()
            print("Using multi-GPU DataParallel:", args.gpu_nums)
            model = nn.DataParallel(model).to(device)
        else:
            args.gpu_nums = 1
            model = model.to(device)
    else:
        args.gpu_nums = 0
        model = model.to(device)

    save_subdir = f"{args.model}_bs{args.batch_size}_gpu{max(args.gpu_nums, 1)}_{args.train_type}"
    args.savedir = os.path.join(args.savedir, args.dataset, save_subdir)
    os.makedirs(args.savedir, exist_ok=True)

    start_epoch = 0
    if args.resume:
        if os.path.isfile(args.resume):
            checkpoint = torch.load(args.resume, map_location=device)
            start_epoch = checkpoint['epoch']
            model.load_state_dict(checkpoint['model'])
            print(f"=====> Loaded checkpoint '{args.resume}' (epoch {checkpoint['epoch']})")
        else:
            print(f"=====> No checkpoint found at '{args.resume}'")

    model.train()
    if use_cuda:
        cudnn.benchmark = True

    log_file_loc = os.path.join(args.savedir, args.logFile)
    if os.path.isfile(log_file_loc):
        logger = open(log_file_loc, 'a')
    else:
        logger = open(log_file_loc, 'w')
        logger.write(f"Parameters: {total_parameters} Seed: {GLOBAL_SEED}")
        logger.write("\nEpoch\t\tLoss(Tr)\tmIOU(val)\tlr")
    logger.flush()

    if args.optim == 'sgd':
        optimizer = torch.optim.SGD(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=args.lr, momentum=0.9, weight_decay=1e-4
        )
    elif args.optim == 'adam':
        optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=args.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-4
        )
    elif args.optim == 'radam':
        optimizer = RAdam(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=args.lr, betas=(0.90, 0.999), eps=1e-8, weight_decay=1e-4
        )
    elif args.optim == 'ranger':
        optimizer = Ranger(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=args.lr, betas=(0.95, 0.999), eps=1e-8, weight_decay=1e-4
        )
    elif args.optim == 'adamw':
        optimizer = AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=args.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-4
        )

    loss_tr_list = []
    val_epochs = []
    miou_val_list = []

    print("=====> Beginning training")
    for epoch in range(start_epoch, args.max_epochs):
        loss_tr, lr = train_one_epoch(args, train_loader, model, criteria, optimizer, epoch, device)
        loss_tr_list.append(loss_tr)

        is_eval_epoch = (epoch % 50 == 0) or (epoch == args.max_epochs - 1)
        if is_eval_epoch:
            val_epochs.append(epoch)
            miou_val, _ = validate(args, val_loader, model, device)
            miou_val_list.append(miou_val)
            logger.write(f"\n{epoch}\t\t{loss_tr:.4f}\t\t{miou_val:.4f}\t\t{lr:.7f}")
            logger.flush()
            print(f"Epoch {epoch}: Train Loss = {loss_tr:.4f}\tmIoU(val) = {miou_val:.4f}\tlr = {lr:.6f}\n")
        else:
            logger.write(f"\n{epoch}\t\t{loss_tr:.4f}\t\t\t\t{lr:.7f}")
            logger.flush()
            print(f"Epoch {epoch}: Train Loss = {loss_tr:.4f}\tlr = {lr:.6f}\n")

        if ((epoch + 1) % args.save_every == 0) or (epoch == args.max_epochs - 1):
            model_file_name = os.path.join(args.savedir, f"model_{epoch + 1}.pth")
            state = {"epoch": epoch + 1, "model": model.state_dict()}
            torch.save(state, model_file_name)

        if is_eval_epoch:
            fig1, ax1 = plt.subplots(figsize=(11, 8))
            ax1.plot(range(start_epoch, epoch + 1), loss_tr_list)
            ax1.set_title("Average training loss vs epochs")
            ax1.set_xlabel("Epochs")
            ax1.set_ylabel("Current loss")
            plt.savefig(os.path.join(args.savedir, "loss_vs_epochs.png"))
            plt.clf()

            fig2, ax2 = plt.subplots(figsize=(11, 8))
            ax2.plot(val_epochs, miou_val_list, label="Val IoU")
            ax2.set_title("Average IoU vs epochs")
            ax2.set_xlabel("Epochs")
            ax2.set_ylabel("Current IoU")
            plt.legend(loc='lower right')
            plt.savefig(os.path.join(args.savedir, "iou_vs_epochs.png"))
            plt.close('all')

    logger.close()


def train_one_epoch(args, train_loader, model, criterion, optimizer, epoch, device):
    model.train()
    epoch_loss = []
    total_batches = len(train_loader)
    st = time.time()

    for iteration, batch in enumerate(train_loader, 0):
        args.per_iter = total_batches
        args.max_iter = args.max_epochs * args.per_iter
        args.cur_iter = epoch * args.per_iter + iteration

        if args.lr_schedule == 'poly':
            lambda1 = lambda _: math.pow((1 - (args.cur_iter / args.max_iter)), args.poly_exp)
            scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda1)
        else:
            scheduler = WarmupPolyLR(
                optimizer,
                T_max=args.max_iter,
                cur_iter=args.cur_iter,
                warmup_factor=1.0 / 3,
                warmup_iters=args.warmup_iters,
                power=args.poly_exp,
            )

        lr = optimizer.param_groups[0]['lr']
        start_time = time.time()

        images, labels, _, _ = batch
        images = images.to(device)
        labels = labels.long().to(device)

        output = model(images)
        loss = criterion(output, labels)
        epoch_loss.append(loss.item())

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        time_taken = time.time() - start_time
        print(
            f"=====> epoch[{epoch + 1}/{args.max_epochs}] "
            f"iter: ({iteration + 1}/{total_batches}) "
            f"\tcur_lr: {lr:.6f} loss: {loss.item():.3f} time: {time_taken:.2f}s"
        )

    time_taken_epoch = time.time() - st
    remain_time = time_taken_epoch * (args.max_epochs - 1 - epoch)
    m, s = divmod(remain_time, 60)
    h, m = divmod(m, 60)
    print(f"Remaining training time = {int(h)}h {int(m)}m {int(s)}s")

    return sum(epoch_loss) / len(epoch_loss), lr


def validate(args, val_loader, model, device):
    model.eval()
    data_list = []
    for images, labels, _, _ in val_loader:
        with torch.no_grad():
            output = model(images.to(device))

        output = output.cpu().data[0].numpy()
        gt = np.asarray(labels[0].numpy(), dtype=np.uint8)
        output = output.transpose(1, 2, 0)

        height, width = gt.shape[:2]
        output = output[:height, :width]
        output = np.asarray(np.argmax(output, axis=2), dtype=np.uint8)
        data_list.append([gt.flatten(), output.flatten()])

    mean_iou, per_class_iu = get_iou(data_list, args.classes)
    return mean_iou, per_class_iu


if __name__ == '__main__':
    start = timeit.default_timer()
    args = parse_args()
    train_model(args)
    end = timeit.default_timer()
    hour = (end - start) / 3600.0
    minute = (hour - int(hour)) * 60
    print(f"Total training time: {int(hour)} hour {int(minute)} minutes")

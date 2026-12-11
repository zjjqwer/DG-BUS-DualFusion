import os
import pickle
from torch.utils import data
from dataset.BUSI import BUSIDataSet, BUSIValDataSet, BUSITestDataSet, BUSITrainInform


def _resolve_list_file(data_dir, dataset, split):
    """Find `<split>_list.txt` or `<dataset>_<split>_list.txt` inside `data_dir`."""
    candidates = [
        os.path.join(data_dir, f"{split}_list.txt"),
        os.path.join(data_dir, f"{dataset}_{split}_list.txt"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(
        f"Split list file not found for dataset '{dataset}' (split '{split}'). "
        f"Expected one of: {candidates}"
    )


def _load_or_compute_inform(data_dir, dataset, list_path, data_root, num_classes=2):
    inform_dir = os.path.join(data_root, "inform")
    os.makedirs(inform_dir, exist_ok=True)
    inform_data_file = os.path.join(inform_dir, f"{dataset}_inform.pkl")

    if not os.path.isfile(inform_data_file):
        print(f"Dataset statistics cache not found at {inform_data_file}; computing...")
        collector = BUSITrainInform(
            data_dir=data_dir,
            classes=num_classes,
            train_set_file=list_path,
            inform_data_file=inform_data_file,
        )
        datas = collector.collectDataAndSave()
        if datas is None:
            raise RuntimeError(f"Failed to compute dataset statistics for '{dataset}'.")
    else:
        print("Loaded dataset statistics:", inform_data_file)
        with open(inform_data_file, "rb") as f:
            datas = pickle.load(f)
    return datas


def build_dataset_train(
    dataset,
    input_size,
    batch_size,
    train_type="train",
    random_scale=True,
    random_mirror=True,
    num_workers=0,
    data_root="./dataset",
    num_classes=2,
):
    """Build training and validation DataLoaders for breast ultrasound datasets."""
    data_dir = os.path.join(data_root, dataset)
    train_data_list = _resolve_list_file(data_dir, dataset, train_type)
    val_data_list = _resolve_list_file(data_dir, dataset, "val")

    datas = _load_or_compute_inform(
        data_dir=data_dir,
        dataset=dataset,
        list_path=train_data_list,
        data_root=data_root,
        num_classes=num_classes,
    )

    train_loader = data.DataLoader(
        BUSIDataSet(
            data_dir,
            train_data_list,
            crop_size=input_size,
            scale=random_scale,
            mirror=random_mirror,
            mean=datas["mean"],
        ),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )

    val_loader = data.DataLoader(
        BUSIValDataSet(
            data_dir,
            val_data_list,
            reshape_size=input_size,
            f_scale=1,
            mean=datas["mean"],
        ),
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return datas, train_loader, val_loader


def build_dataset_test(
    dataset,
    num_workers=1,
    input_size=(512, 512),
    data_root="./dataset",
    num_classes=2,
):
    """Build test DataLoader for in-domain or cross-domain breast ultrasound evaluation."""
    data_dir = os.path.join(data_root, dataset)
    test_data_list = _resolve_list_file(data_dir, dataset, "test")

    # Prefer training split statistics if available, otherwise fall back to test split
    try:
        stats_list = _resolve_list_file(data_dir, dataset, "train")
    except FileNotFoundError:
        stats_list = test_data_list

    datas = _load_or_compute_inform(
        data_dir=data_dir,
        dataset=dataset,
        list_path=stats_list,
        data_root=data_root,
        num_classes=num_classes,
    )

    test_loader = data.DataLoader(
        BUSITestDataSet(
            data_dir,
            test_data_list,
            input_size=input_size,
            mean=datas["mean"],
        ),
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return datas, test_loader

import os
import os.path as osp
import pickle
import random
import cv2
import numpy as np
from torch.utils import data


class BUSIDataSet(data.Dataset):
    """Training dataset loader for 2D breast ultrasound lesion segmentation."""

    def __init__(self, root='', list_path='', max_iters=None, crop_size=(512, 512),
                 mean=(128, 128, 128), scale=True, mirror=True, ignore_label=None):
        self.root = root
        self.list_path = list_path
        self.crop_h, self.crop_w = crop_size
        self.scale = scale
        self.ignore_label = ignore_label
        self.mean = mean
        self.is_mirror = mirror
        self.img_ids = [i_id.strip() for i_id in open(list_path) if i_id.strip()]
        if max_iters is not None:
            self.img_ids = self.img_ids * int(np.ceil(float(max_iters) / len(self.img_ids)))
        self.files = []

        for name in self.img_ids:
            parts = name.split()
            img_file = osp.join(self.root, parts[0])
            label_file = osp.join(self.root, parts[1])
            self.files.append({
                "img": img_file,
                "label": label_file,
                "name": name
            })

        print("Length of training set:", len(self.files))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        datafiles = self.files[index]
        image = cv2.imread(datafiles["img"], cv2.IMREAD_COLOR)
        label = cv2.imread(datafiles["label"], cv2.IMREAD_GRAYSCALE)
        if image is None or label is None:
            raise FileNotFoundError(
                f"Failed to read image or label: {datafiles['img']}, {datafiles['label']}"
            )

        size = image.shape
        name = datafiles["name"]
        if self.scale:
            scale_factors = [0.75, 1.0, 1.25, 1.5, 1.75, 2.0]
            f_scale = scale_factors[random.randint(0, len(scale_factors) - 1)]
            image = cv2.resize(image, None, fx=f_scale, fy=f_scale, interpolation=cv2.INTER_LINEAR)
            label = cv2.resize(label, None, fx=f_scale, fy=f_scale, interpolation=cv2.INTER_NEAREST)

        label = cv2.resize(label, (self.crop_w, self.crop_h), interpolation=cv2.INTER_NEAREST)
        image = cv2.resize(image, (self.crop_w, self.crop_h), interpolation=cv2.INTER_NEAREST)
        image = np.asarray(image, np.float32)

        image -= self.mean
        image = image[:, :, ::-1]  # BGR -> RGB

        img_h, img_w = label.shape
        pad_h = max(self.crop_h - img_h, 0)
        pad_w = max(self.crop_w - img_w, 0)
        if pad_h > 0 or pad_w > 0:
            img_pad = cv2.copyMakeBorder(
                image, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=(0.0, 0.0, 0.0)
            )
            label_pad = cv2.copyMakeBorder(
                label, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=(0,)
            )
        else:
            img_pad, label_pad = image, label

        img_h, img_w = label_pad.shape
        h_off = random.randint(0, img_h - self.crop_h)
        w_off = random.randint(0, img_w - self.crop_w)
        image = np.asarray(img_pad[h_off: h_off + self.crop_h, w_off: w_off + self.crop_w], np.float32)
        label = np.asarray(label_pad[h_off: h_off + self.crop_h, w_off: w_off + self.crop_w], np.float32)

        image = image.transpose((2, 0, 1))  # HWC -> CHW

        if self.is_mirror:
            flip = np.random.choice(2) * 2 - 1
            image = image[:, :, ::flip]
            label = label[:, ::flip]

        return image.copy(), label.copy(), np.array(size), name


class BUSIValDataSet(data.Dataset):
    """Validation dataset loader for 2D breast ultrasound lesion segmentation."""

    def __init__(self, root='', list_path='', reshape_size=(512, 512),
                 f_scale=1, mean=(128, 128, 128), ignore_label=255):
        self.root = root
        self.reshape_size = reshape_size
        self.list_path = list_path
        self.ignore_label = ignore_label
        self.mean = mean
        self.f_scale = f_scale
        self.img_ids = [i_id.strip() for i_id in open(list_path) if i_id.strip()]
        self.files = []
        for name in self.img_ids:
            parts = name.split()
            img_file = osp.join(self.root, parts[0])
            label_file = osp.join(self.root, parts[1])
            image_name = osp.splitext(osp.basename(parts[0]))[0]
            self.files.append({
                "img": img_file,
                "label": label_file,
                "name": image_name
            })

        print("Length of validation set:", len(self.files))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        datafiles = self.files[index]
        image = cv2.imread(datafiles["img"], cv2.IMREAD_COLOR)
        label = cv2.imread(datafiles["label"], cv2.IMREAD_GRAYSCALE)
        if image is None or label is None:
            raise FileNotFoundError(
                f"Failed to read image or label: {datafiles['img']}, {datafiles['label']}"
            )

        size = image.shape
        resize = self.reshape_size
        name = datafiles["name"]
        if self.f_scale != 1:
            image = cv2.resize(image, None, fx=self.f_scale, fy=self.f_scale, interpolation=cv2.INTER_LINEAR)
        if not size[:2] == resize:
            image = cv2.resize(image, resize, interpolation=cv2.INTER_LINEAR)
            label = cv2.resize(label, resize, interpolation=cv2.INTER_NEAREST)
            size = resize

        image = np.asarray(image, np.float32)
        image -= self.mean
        image = image[:, :, ::-1]  # BGR -> RGB
        image = image.transpose((2, 0, 1))  # HWC -> CHW

        return image.copy(), label.copy(), np.array(size), name


class BUSITestDataSet(data.Dataset):
    """Test dataset loader for 2D breast ultrasound lesion segmentation."""

    def __init__(self, root='', list_path='', input_size=(512, 512),
                 mean=(128, 128, 128), ignore_label=255):
        self.root = root
        self.resize_shape = input_size
        self.list_path = list_path
        self.ignore_label = ignore_label
        self.mean = mean
        self.img_ids = [i_id.strip() for i_id in open(list_path) if i_id.strip()]
        self.files = []
        for name in self.img_ids:
            parts = name.split()
            img_file = osp.join(self.root, parts[0])
            label_file = osp.join(self.root, parts[1])
            image_name = osp.splitext(osp.basename(parts[0]))[0]
            self.files.append({
                "img": img_file,
                "label": label_file,
                "name": image_name
            })
        print("Length of test set:", len(self.files))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        datafiles = self.files[index]
        resize = self.resize_shape
        image = cv2.imread(datafiles["img"], cv2.IMREAD_COLOR)
        label = cv2.imread(datafiles["label"], cv2.IMREAD_GRAYSCALE)
        if image is None or label is None:
            raise FileNotFoundError(
                f"Failed to read image or label: {datafiles['img']}, {datafiles['label']}"
            )
        size = image.shape
        name = datafiles["name"]
        if not size[:2] == resize:
            image = cv2.resize(image, resize, interpolation=cv2.INTER_LINEAR)
            label = cv2.resize(label, resize, interpolation=cv2.INTER_NEAREST)
            size = resize
        image = np.asarray(image, np.float32)

        image -= self.mean
        image = image[:, :, ::-1]  # BGR -> RGB
        image = image.transpose((2, 0, 1))  # HWC -> CHW

        return image.copy(), label.copy(), np.array(size), name


class BUSITrainInform:
    """Compute dataset statistics (channel mean, std, and class weights) for class imbalance."""

    def __init__(self, data_dir='', classes=2, train_set_file="",
                 inform_data_file="", normVal=1.10):
        self.data_dir = data_dir
        self.classes = classes
        self.classWeights = np.ones(self.classes, dtype=np.float32)
        self.normVal = normVal
        self.mean = np.zeros(3, dtype=np.float32)
        self.std = np.zeros(3, dtype=np.float32)
        self.train_set_file = train_set_file
        self.inform_data_file = inform_data_file

    def compute_class_weights(self, histogram):
        normHist = histogram / np.sum(histogram)
        for i in range(self.classes):
            self.classWeights[i] = 1 / (np.log(self.normVal + normHist[i]))

    def readWholeTrainSet(self, fileName, train_flag=True):
        global_hist = np.zeros(self.classes, dtype=np.float32)
        no_files = 0
        list_file = fileName if osp.isabs(fileName) else osp.join(self.data_dir, fileName)

        with open(list_file, 'r') as textFile:
            for line in textFile:
                line_arr = line.split()
                if len(line_arr) < 2:
                    continue
                img_file = osp.join(self.data_dir.strip(), line_arr[0].strip())
                label_file = osp.join(self.data_dir.strip(), line_arr[1].strip())

                label_img = cv2.imread(label_file, 0)
                if label_img is None:
                    raise FileNotFoundError(f"Label image not found: {label_file}")
                unique_values = np.unique(label_img)
                max_val = max(unique_values)
                min_val = min(unique_values)

                if train_flag:
                    hist = np.histogram(label_img, self.classes, [0, self.classes - 1])
                    global_hist += hist[0]

                    rgb_img = cv2.imread(img_file)
                    if rgb_img is None:
                        raise FileNotFoundError(f"Input image not found: {img_file}")
                    self.mean[0] += np.mean(rgb_img[:, :, 0])
                    self.mean[1] += np.mean(rgb_img[:, :, 1])
                    self.mean[2] += np.mean(rgb_img[:, :, 2])

                    self.std[0] += np.std(rgb_img[:, :, 0])
                    self.std[1] += np.std(rgb_img[:, :, 1])
                    self.std[2] += np.std(rgb_img[:, :, 2])
                else:
                    print("Only training set statistics can be collected.")

                if max_val > (self.classes - 1) or min_val < 0:
                    print('Warning: label values should be in [0, classes - 1]. Found:', unique_values)
                    print('Label Image:', label_file)
                no_files += 1

        self.mean /= no_files
        self.std /= no_files
        self.compute_class_weights(global_hist)
        return 0

    def collectDataAndSave(self):
        print('Processing dataset statistics...')
        return_val = self.readWholeTrainSet(fileName=self.train_set_file)

        if return_val == 0:
            data_dict = {
                'mean': self.mean,
                'std': self.std,
                'classWeights': self.classWeights,
            }
            inform_dir = osp.dirname(self.inform_data_file)
            if inform_dir:
                os.makedirs(inform_dir, exist_ok=True)
            with open(self.inform_data_file, "wb") as f:
                pickle.dump(data_dict, f)
            return data_dict
        return None

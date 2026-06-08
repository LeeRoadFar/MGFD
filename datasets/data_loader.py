import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import itertools

Image.MAX_IMAGE_PIXELS = None


class SemiBatchSampler(torch.utils.data.Sampler):
    """Batch sampler that iterates labeled and unlabeled indices separately."""
    def __init__(self, primary_indices, secondary_indices, batch_size, secondary_batch_size):
        self.primary_indices = primary_indices
        self.secondary_indices = secondary_indices
        self.secondary_batch_size = secondary_batch_size
        self.primary_batch_size = batch_size - secondary_batch_size

        assert len(self.primary_indices) >= self.primary_batch_size > 0
        assert len(self.secondary_indices) >= self.secondary_batch_size > 0

    def __iter__(self):
        primary_iter = _iterate_once(self.primary_indices)
        secondary_iter = _iterate_eternally(self.secondary_indices)
        return (
            primary_batch + secondary_batch
            for (primary_batch, secondary_batch) in zip(
                _grouper(primary_iter, self.primary_batch_size),
                _grouper(secondary_iter, self.secondary_batch_size),
            )
        )

    def __len__(self):
        return len(self.primary_indices) // self.primary_batch_size


def _iterate_once(iterable):
    return np.random.permutation(iterable)


def _iterate_eternally(indices):
    def infinite_shuffles():
        while True:
            yield np.random.permutation(indices)
    return itertools.chain.from_iterable(infinite_shuffles())


def _grouper(iterable, n):
    args = [iter(iterable)] * n
    return zip(*args)


class DualAugmentWeakDataset(Dataset):
    """Dataset with two weak augmentations for co-training."""
    def __init__(self, args, files):
        super().__init__()
        self.files = files
        self.train_transform_w1 = A.Compose([
            A.SmallestMaxSize(max_size=args.input_size),
            A.RandomCrop(height=args.crop_size, width=args.crop_size),
            A.RandomRotate90(),
            A.HorizontalFlip(p=0.5),
            A.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                        std=[0.26862954, 0.26130258, 0.27577711]),
            ToTensorV2()
        ])
        self.train_transform_w2 = A.Compose([
            A.SmallestMaxSize(max_size=args.input_size),
            A.RandomCrop(height=args.crop_size, width=args.crop_size),
            A.RandomRotate90(),
            A.HorizontalFlip(p=0.5),
            A.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                        std=[0.26862954, 0.26130258, 0.27577711]),
            ToTensorV2()
        ])

    def __getitem__(self, index):
        cur_item = self.files[index]
        image_path = cur_item['img']
        image = Image.open(image_path).convert('RGB')
        cls_label = cur_item['label']
        image = np.array(image)
        image_w1 = self.train_transform_w1(image=image)["image"]
        image_w2 = self.train_transform_w2(image=image)["image"]
        return {"img1": image_w1, "img2": image_w2, "label": cls_label, "img_name": image_path}

    def __len__(self):
        return len(self.files)


class DualAugmentDataset(Dataset):
    """
    Dataset with two distinct augmentation strategies:
    - Branch 1 (SwinT): color/texture/noise perturbations
    - Branch 2 (ResNet): geometric/spatial transformations
    """
    def __init__(self, args, files):
        super().__init__()
        self.files = files

        self.train_transform_w1 = A.Compose([
            A.SmallestMaxSize(max_size=args.input_size),
            A.RandomCrop(height=args.crop_size, width=args.crop_size),
            A.HorizontalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.OneOf([
                A.CLAHE(clip_limit=2.0, p=0.5),
                A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5),
            ], p=0.8),
            A.Blur(blur_limit=3, p=0.2),
            A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=0.2),
            A.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                        std=[0.26862954, 0.26130258, 0.27577711]),
            ToTensorV2()
        ])

        self.train_transform_w2 = A.Compose([
            A.SmallestMaxSize(max_size=args.input_size),
            A.RandomCrop(height=args.crop_size, width=args.crop_size),
            A.Affine(translate_percent=(-0.1, 0.1),
                     scale=(0.9, 1.1),
                     rotate=(-45, 45),
                     p=0.8),
            A.HorizontalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.OneOf([
                A.ElasticTransform(alpha=1, sigma=50, p=0.3),
            ], p=0.5),
            A.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                        std=[0.26862954, 0.26130258, 0.27577711]),
            ToTensorV2()
        ])

    def __getitem__(self, index):
        cur_item = self.files[index]
        image_path = cur_item['img']
        image = Image.open(image_path).convert('RGB')
        cls_label = cur_item['label']
        image = np.array(image)
        image_w1 = self.train_transform_w1(image=image)["image"]
        image_w2 = self.train_transform_w2(image=image)["image"]
        return {"img1": image_w1, "img2": image_w2, "label": cls_label, "img_name": image_path}

    def __len__(self):
        return len(self.files)


class EvalDataset(Dataset):
    """Evaluation dataset with minimal preprocessing."""
    def __init__(self, args, files):
        super().__init__()
        self.files = files
        self.transform = A.Compose([
            A.SmallestMaxSize(max_size=args.input_size),
            A.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                        std=[0.26862954, 0.26130258, 0.27577711]),
            ToTensorV2(),
        ])

    def __getitem__(self, index):
        cur_item = self.files[index]
        image_path = cur_item['img']
        label = cur_item['label']
        image = np.array(Image.open(image_path).convert('RGB'))
        transformed = self.transform(image=image)
        return {"img": transformed["image"], "label": label, 'img_name': image_path}

    def __len__(self):
        return len(self.files)


def get_loader(args, ds, shuffle=True, drop=False):
    return DataLoader(
        ds, batch_size=args.batch_size, shuffle=shuffle,
        num_workers=args.num_workers, pin_memory=False, drop_last=drop
    )


def get_train_loader_ssl(args, ds, labeled_idxs, unlabeled_idxs):
    batch_sampler = SemiBatchSampler(
        labeled_idxs, unlabeled_idxs, args.batch_size, args.batch_size - args.labeled_bs)
    return DataLoader(
        ds, batch_sampler=batch_sampler,
        num_workers=args.num_workers, pin_memory=False
    )

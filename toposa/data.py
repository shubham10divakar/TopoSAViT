"""PlantVillage loaders with the notebook's transforms and 80/20 split."""
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def eval_transform(size):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def train_transform(size):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(25),
        transforms.RandomResizedCrop(size, scale=(0.75, 1.0)),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


class LeafDataset(Dataset):
    """Yields (HWC float image, one-hot label)."""

    def __init__(self, samples, num_classes, transform):
        self.samples, self.transform = samples, transform
        self.labels = np.array([label for _, label in samples])
        self.eye = torch.eye(num_classes)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        image = self.transform(datasets.folder.default_loader(path))
        return image.permute(1, 2, 0), self.eye[label]


def split_samples(data_dir, cfg):
    """Return (train, val) lists of (path, label), as torch random_split does."""
    folder = datasets.ImageFolder(data_dir)
    missing = [c for c in cfg.classes if c not in folder.class_to_idx]
    if missing:
        raise FileNotFoundError(f"Class folders missing in {data_dir}: {missing}")
    label = {folder.class_to_idx[c]: i for i, c in enumerate(cfg.classes)}
    samples = [(p, label[y]) for p, y in folder.samples if y in label]
    order = torch.randperm(
        len(samples), generator=torch.Generator().manual_seed(cfg.seed)).tolist()
    cut = int(0.8 * len(samples))
    return [samples[i] for i in order[:cut]], [samples[i] for i in order[cut:]]


def get_loaders(data_dir, cfg):
    train, val = split_samples(data_dir, cfg)
    train = LeafDataset(train, cfg.num_classes, train_transform(cfg.img_size))
    val = LeafDataset(val, cfg.num_classes, eval_transform(cfg.img_size))
    kw = dict(batch_size=cfg.batch_size, num_workers=cfg.num_workers)
    return (DataLoader(train, shuffle=True, drop_last=True, **kw),
            DataLoader(val, shuffle=False, **kw))

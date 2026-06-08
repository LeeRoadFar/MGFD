"""
Self-supervised pre-training and intelligent initial sample selection.
"""
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from sklearn.cluster import KMeans

from datasets.data_loader import DualAugmentWeakDataset, EvalDataset, get_loader
from networks.backbones import ResNetFeatureExtractor


def infonce_loss(features1, features2, temperature=0.07):
    """InfoNCE contrastive loss. Treats augmented views of the same image as positive pairs."""
    f1, f2 = F.normalize(features1, dim=-1), F.normalize(features2, dim=-1)
    logits = torch.matmul(f1, f2.T) / temperature
    return F.cross_entropy(logits, torch.arange(len(f1)).long().cuda())


def self_supervised_pretrain(args, all_files, l, writer=None):
    """
    Pre-trains a feature extractor on all unlabeled data using contrastive learning.
    The learned representations capture semantic structure for downstream selection.
    """
    l.info("=== Self-Supervised Pre-training ===")
    dataset = DualAugmentWeakDataset(args, files=all_files)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True)

    model = ResNetFeatureExtractor(pretrain=True, num_classes=args.num_class).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.ssl_lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.ssl_epochs, eta_min=1e-6)
    scaler = torch.cuda.amp.GradScaler()

    model.train()
    for epoch in tqdm(range(args.ssl_epochs), desc="SSL"):
        total_loss = 0
        for batch in loader:
            x1, x2 = batch['img1'].cuda(), batch['img2'].cuda()
            optimizer.zero_grad()
            with torch.cuda.amp.autocast():
                _, f1 = model(x1, need_feature=True, mapping=True)
                _, f2 = model(x2, need_feature=True, mapping=True)
                loss = infonce_loss(f1, f2, temperature=args.ssl_temperature)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()
        scheduler.step()
        if writer:
            writer.add_scalar('SSL/Loss', total_loss / len(loader), epoch)

    l.info("=== SSL Pre-training Complete ===")
    return model


@torch.no_grad()
def intelligent_initial_selection(ssl_model, all_files, n_initial, args, l, writer=None):
    """
    Selects a diverse initial labeled set using K-means on SSL features.
    Picks the sample closest to each cluster center for maximal coverage.
    """
    l.info("=== Intelligent Initial Selection ===")
    ssl_model.eval()

    features, names = [], []
    loader = get_loader(args, EvalDataset(args, files=all_files))
    for batch in loader:
        _, feats = ssl_model(batch['img'].cuda(), need_feature=True, mapping=True)
        features.append(feats.cpu())
        names.extend(batch['img_name'])
    features = torch.cat(features).numpy()

    kmeans = KMeans(n_clusters=n_initial, init='k-means++', n_init=10, random_state=args.seed).fit(features)
    selected = []
    for i in range(n_initial):
        mask = kmeans.labels_ == i
        idx = np.where(mask)[0][np.argmin(np.sum((features[mask] - kmeans.cluster_centers_[i]) ** 2, axis=1))]
        selected.append(all_files[idx])

    l.info(f"Selected {len(selected)} samples")
    return selected

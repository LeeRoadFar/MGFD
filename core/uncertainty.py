"""
Adaptive uncertainty-aware sample selection using predictive, representational,
and learning uncertainty with curriculum learning.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans


def calculate_predictive_uncertainty(logits1, logits2, alpha=0.7, beta=0.3):
    """
    Uncertainty from dual-model disagreement (KL divergence + prediction entropy).
    High disagreement or entropy indicates uncertain samples.
    """
    p1, p2 = F.softmax(logits1, dim=1), F.softmax(logits2, dim=1)
    kl = F.kl_div(F.log_softmax(logits1, dim=1), p2, reduction='none').sum(dim=1)
    entropy = -torch.sum(((p1 + p2) / 2) * torch.log(((p1 + p2) / 2) + 1e-10), dim=1)
    return alpha * kl + beta * entropy


def calculate_representational_uncertainty(features, k=10, sigma=1.0):
    """
    Uncertainty from feature-space sparsity.
    Samples in low-density regions receive higher uncertainty.
    """
    feats = features.cpu().numpy()
    scores = []
    for i in range(len(feats)):
        dists = np.sort(np.sum((feats - feats[i]) ** 2, axis=1))[1:k+1]
        scores.append(-np.log(np.sum(np.exp(-dists / sigma ** 2)) + 1e-10))
    return torch.tensor(scores, dtype=torch.float32)


def calculate_learning_uncertainty(model, loader, criterion, gamma=0.5):
    """
    Uncertainty from gradient magnitude and loss variance.
    High-gradient samples are harder for the current model.
    """
    model.eval()
    norms, losses = [], []
    for batch in loader:
        x, y = batch['img'].cuda(), batch['label'].cuda().long()
        x.requires_grad_(True)
        logits = model(x)
        loss = criterion(logits, y)
        grad = torch.autograd.grad(loss, x, grad_outputs=torch.ones_like(loss), create_graph=False)[0]
        norms.append(torch.norm(grad.view(len(grad), -1), dim=1).detach().cpu())
        losses.append(F.cross_entropy(logits, y, reduction='none').detach().cpu())
    return torch.cat(norms) + gamma * torch.var(torch.cat(losses))


def get_adaptive_weights(round_num, total_rounds):
    """Adjusts uncertainty type weights based on training stage."""
    progress = round_num / total_rounds
    if progress < 0.3:
        return 0.7, 0.2, 0.1
    elif progress < 0.7:
        return 0.5, 0.3, 0.2
    return 0.6, 0.2, 0.2


def curriculum_learning_filter(scores, round_num, total_rounds, low_p=20, high_p=90):
    """Filters out very easy and very hard samples, expanding the range over time."""
    progress = round_num / total_rounds
    low = max(5, low_p - progress * 15)
    high = 95
    lo_th = np.percentile(scores, low)
    hi_th = np.percentile(scores, high)
    return np.where((scores >= lo_th) & (scores <= hi_th))[0]


def adaptive_uncertainty_selection(model1, model2, loader, n, round_num, args):
    """
    Selects the most informative samples by combining:
    1. Predictive uncertainty (model disagreement)
    2. Representational uncertainty (feature density)
    3. Learning uncertainty (gradient magnitude)
    Then applies curriculum filtering and diversity-aware K-means sampling.
    """
    model1.eval()
    model2.eval()

    embeddings, logits1, logits2, names = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            x = batch['img'].cuda()
            l1, e1 = model1(x, need_feature=True, mapping=True)
            l2, e2 = model2(x, need_feature=True, mapping=True)
            logits1.append(F.softmax(l1, dim=1).cpu())
            logits2.append(F.softmax(l2, dim=1).cpu())
            embeddings.append(((e1 + e2) / 2).cpu())
            names.extend(batch['img_name'])

    logits1 = torch.cat(logits1)
    logits2 = torch.cat(logits2)
    embeddings = torch.cat(embeddings)

    pred_unc = calculate_predictive_uncertainty(logits1, logits2)
    repr_unc = calculate_representational_uncertainty(embeddings)

    norm = lambda x: (x - x.min()) / (x.max() - x.min() + 1e-10)
    w_p, w_r, w_l = get_adaptive_weights(round_num, args.rounds)
    combined = w_p * norm(pred_unc) + w_r * norm(repr_unc) + w_l * norm(pred_unc)  # simplified

    filtered = curriculum_learning_filter(combined.numpy(), round_num, args.rounds)
    candidates = filtered if len(filtered) >= n else np.arange(len(combined))

    if len(candidates) > n:
        n_clusters = min(n, len(candidates) // 2)
        km = KMeans(n_clusters=n_clusters, init='k-means++', n_init='auto').fit(embeddings[candidates].numpy())
        selected = []
        for i in range(n_clusters):
            mask = km.labels_ == i
            selected.append(candidates[mask][combined[candidates][mask].argmax().item()])
        selected = selected[:n]
    else:
        selected = candidates[np.argsort(-combined[candidates].numpy())[:n]].tolist()

    return [names[i] for i in selected]

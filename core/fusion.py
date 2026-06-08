"""
Cross-modal attention fusion and enhanced semi-supervised learning framework.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossModalAttentionFusion(nn.Module):
    """
    Fuses features from dual branches via cross-attention.
    Each branch's features attend to the other, then adaptively combine.
    """
    def __init__(self, feature_dim=128, num_heads=8, dropout=0.1, num_classes=7):
        super().__init__()
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=feature_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.fusion_classifier = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 2), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(feature_dim // 2, num_classes))
        self.adaptive_weight = nn.Parameter(torch.ones(2))

    def forward(self, features1, features2):
        seq1, seq2 = features1.unsqueeze(1), features2.unsqueeze(1)
        attended1, _ = self.cross_attention(seq1, seq2, seq2)
        attended2, _ = self.cross_attention(seq2, seq1, seq1)
        weights = F.softmax(self.adaptive_weight, dim=0)
        fused = weights[0] * attended1.squeeze(1) + weights[1] * attended2.squeeze(1)
        return fused, self.fusion_classifier(fused)


class ProgressiveKnowledgeDistillation:
    """
    Distills knowledge from the fused teacher to each branch.
    Distillation weight increases over training to gradually rely more on ensemble knowledge.
    """
    def __init__(self, temperature=4.0):
        self.temperature = temperature

    def compute_distillation_loss(self, student_logits, teacher_logits, labels=None, epoch=0, max_epochs=200):
        student_probs = F.log_softmax(student_logits / self.temperature, dim=1)
        teacher_probs = F.softmax(teacher_logits / self.temperature, dim=1)
        kd_loss = F.kl_div(student_probs, teacher_probs.detach(), reduction='batchmean') * (self.temperature ** 2)

        progress = epoch / max_epochs
        distill_weight = 0.3 if progress < 0.3 else (0.8 if progress > 0.7 else 0.5)

        if labels is not None:
            ce_loss = F.cross_entropy(student_logits, labels)
            return (1 - distill_weight) * ce_loss + distill_weight * kd_loss, kd_loss
        return kd_loss, kd_loss


class ConsistencyRegularization:
    """
    Enforces prediction consistency between the two branches under different augmentations.
    Uses a sigmoid ramp-up to gradually introduce this constraint.
    """
    def __init__(self, rampup_length=80, weight=1.0):
        self.rampup_length = rampup_length
        self.weight = weight

    def compute_consistency_loss(self, logits1, logits2, epoch):
        rampup = min(1.0, epoch / self.rampup_length) if self.rampup_length > 0 else 1.0
        consistency_weight = self.weight * float(rampup)
        return consistency_weight * F.mse_loss(F.softmax(logits1, dim=1), F.softmax(logits2, dim=1))


class AdaptiveThresholdController:
    """
    Dynamically adjusts the pseudo-label confidence threshold based on
    model agreement rate and training progress.
    """
    def __init__(self, initial=0.7, min_val=0.6, max_val=0.95):
        self.threshold = initial
        self.min_val, self.max_val = min_val, max_val

    def update_threshold(self, agreement_rate, epoch, total_epochs):
        base = self.min_val + (self.max_val - self.min_val) * (epoch / total_epochs)
        adjustment = -0.05 if agreement_rate > 0.8 else (0.1 if agreement_rate < 0.6 else 0)
        self.threshold = max(self.min_val, min(self.max_val, base + adjustment))
        return self.threshold


class EnhancedSSLFramework:
    """
    Integrates feature fusion, knowledge distillation, and consistency regularization
    into a unified semi-supervised learning loss.
    """
    def __init__(self, fusion_module, distiller, regularizer):
        self.fusion = fusion_module
        self.distiller = distiller
        self.regularizer = regularizer

    def compute_enhanced_ssl_loss(self, logits1, features1, logits2, features2,
                                  labels, epoch, args, pseudo_threshold=0.95):
        _, fusion_logits = self.fusion(features1, features2)
        labeled_bs = args.labeled_bs
        labeled_labels = labels[:labeled_bs]

        sup_loss = (F.cross_entropy(logits1[:labeled_bs], labeled_labels)
                    + F.cross_entropy(logits2[:labeled_bs], labeled_labels)
                    + F.cross_entropy(fusion_logits[:labeled_bs], labeled_labels))

        kd1, _ = self.distiller.compute_distillation_loss(
            logits1[:labeled_bs], fusion_logits[:labeled_bs], labeled_labels, epoch, args.epochs)
        kd2, _ = self.distiller.compute_distillation_loss(
            logits2[:labeled_bs], fusion_logits[:labeled_bs], labeled_labels, epoch, args.epochs)
        kd_loss = kd1 + kd2

        pseudo_loss = torch.tensor(0.0).cuda()
        kd_unlabeled = torch.tensor(0.0).cuda()
        unlabeled_l1 = logits1[labeled_bs:]
        if unlabeled_l1.size(0) > 0:
            unlabeled_fusion = fusion_logits[labeled_bs:]
            with torch.no_grad():
                probs = F.softmax(unlabeled_fusion, dim=1)
                max_probs, pseudo_labels = probs.max(dim=1)
                mask = max_probs > pseudo_threshold
            if mask.sum() > 0:
                pseudo_loss = (F.cross_entropy(unlabeled_l1[mask], pseudo_labels[mask])
                               + F.cross_entropy(logits2[labeled_bs:][mask], pseudo_labels[mask]))
                ku1, _ = self.distiller.compute_distillation_loss(
                    unlabeled_l1[mask], unlabeled_fusion[mask], None, epoch, args.epochs)
                ku2, _ = self.distiller.compute_distillation_loss(
                    logits2[labeled_bs:][mask], unlabeled_fusion[mask], None, epoch, args.epochs)
                kd_unlabeled = ku1 + ku2

        consistency_loss = self.regularizer.compute_consistency_loss(logits1, logits2, epoch)
        total_kd = kd_loss + kd_unlabeled

        total = (sup_loss + 0.5 * total_kd + 0.5 * pseudo_loss + 0.5 * consistency_loss)
        loss_dict = {'supervised': sup_loss.item(), 'kd': total_kd.item(),
                     'pseudo': pseudo_loss.item(), 'consistency': consistency_loss.item()}
        return total, loss_dict


def simple_instance_contrastive_loss(feature1, feature2, pseudo_labels_confidence, temperature=0.15):
    """
    Instance-level contrastive loss. For each anchor, pulls its positive pair
    together and pushes apart negative pairs (different pseudo-labels).
    """
    f1, f2 = F.normalize(feature1, dim=-1), F.normalize(feature2, dim=-1)
    loss, count = 0.0, 1e-8

    for i in range(len(f2)):
        if pseudo_labels_confidence[i] == -1:
            continue
        pos = torch.exp(F.cosine_similarity(f2[i].unsqueeze(0), f1[i].unsqueeze(0)) / temperature)
        neg = 0
        for j in range(len(f2)):
            if i != j and pseudo_labels_confidence[j] != -1 and pseudo_labels_confidence[j] != pseudo_labels_confidence[i]:
                neg += torch.exp(F.cosine_similarity(f2[i].unsqueeze(0), f2[j].unsqueeze(0)) / temperature)
                neg += torch.exp(F.cosine_similarity(f1[i].unsqueeze(0), f1[j].unsqueeze(0)) / temperature)
        if neg > 0:
            loss += -torch.log(pos / (pos + neg))
            count += 1

    return loss / count if count > 1 else torch.tensor(0.0).cuda()

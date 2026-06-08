"""
Training infrastructure: training loop, evaluation, and utility functions.
"""
import copy
import os
import time
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.cuda.amp
import sklearn.metrics as metrics
from sklearn.preprocessing import label_binarize
from sklearn.manifold import TSNE
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm

from networks.backbones import ResNetFeatureExtractor
from networks.swin_transformer import SwinTransformerWithProjection
from core.fusion import (
    CrossModalAttentionFusion,
    ProgressiveKnowledgeDistillation,
    ConsistencyRegularization,
    AdaptiveThresholdController,
    EnhancedSSLFramework,
    simple_instance_contrastive_loss,
)


def seed_torch(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def accuracy(output, target, topk=(1,)):
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


def get_files(data_csv):
    import pandas as pd
    data = pd.read_csv(data_csv)
    data_name = data.iloc[:, 0]
    data_label = data.iloc[:, 1]
    data_label = np.array(data_label).astype(np.uint8)
    data_name = data_name.to_list()
    new_file = [{"img": img, "label": label} for img, label in zip(data_name, data_label)]
    return new_file


def visualize_tsne(features, labels, num_class, save_path):
    if len(features) < 2:
        return
    n_samples = features.shape[0]
    perplexity = min(30, max(1, n_samples - 1))
    tsne = TSNE(n_components=2, init='pca', random_state=42, perplexity=perplexity, learning_rate='auto')
    emb_2d = tsne.fit_transform(features)
    plt.figure(figsize=(7, 6))
    cmap = plt.get_cmap('tab20' if num_class > 10 else 'tab10')
    for c in range(num_class):
        idx = (labels == c)
        if idx.sum() > 0:
            plt.scatter(emb_2d[idx, 0], emb_2d[idx, 1], s=8, alpha=0.7, color=cmap(c % cmap.N), label=str(c))
    plt.legend(markerscale=2, fontsize=8, frameon=False, ncol=min(5, num_class))
    plt.xticks([])
    plt.yticks([])
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def train(train_loader, validation_loader, test_loader, l, round_num, args, custom_epochs=None):
    # Initialize dual models
    model1 = SwinTransformerWithProjection(pretrain=True, num_classes=args.num_class).cuda()
    optimizer1 = torch.optim.SGD(model1.parameters(), lr=args.lr, weight_decay=args.weight_decay, momentum=0.9)

    model2 = ResNetFeatureExtractor(pretrain=True, num_classes=args.num_class).cuda()
    optimizer2 = torch.optim.SGD(model2.parameters(), lr=args.lr, weight_decay=args.weight_decay, momentum=0.9)

    # Initialize enhanced SSL framework
    feature_dim = 128
    feature_fusion_module = CrossModalAttentionFusion(
        feature_dim=feature_dim, num_heads=8, dropout=0.1, num_classes=args.num_class
    ).cuda()
    knowledge_distiller = ProgressiveKnowledgeDistillation(temperature=4.0)
    consistency_regularizer = ConsistencyRegularization(consistency_ramp_up_length=80, consistency_weight=1.0)
    threshold_controller = AdaptiveThresholdController()

    ssl_framework = EnhancedSSLFramework(
        feature_fusion_module, knowledge_distiller, consistency_regularizer
    )

    fusion_optimizer = torch.optim.SGD(
        feature_fusion_module.parameters(), lr=args.lr, weight_decay=args.weight_decay, momentum=0.9
    )

    train_epochs_per_round = custom_epochs if custom_epochs is not None else args.epochs
    l.info(f"Training for {train_epochs_per_round} epochs in round {round_num + 1}")
    max_val_accuracy = 0
    best_model1, best_model2 = None, None
    best_val_results = {'accuracy': 0, 'f1': 0, 'precision': 0, 'recall': 0, 'auc': 0, 'epoch': -1}

    early_stopping_counter = 0
    best_val_loss = float('inf')
    early_stop = False

    scaler = torch.cuda.amp.GradScaler()

    scheduler1 = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer1, T_max=train_epochs_per_round)
    scheduler2 = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer2, T_max=train_epochs_per_round)
    fusion_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(fusion_optimizer, T_max=train_epochs_per_round)

    for epoch in tqdm(range(train_epochs_per_round)):
        if early_stop and args.early_stopping:
            l.info(f"Early stopping triggered at epoch {epoch}")
            break

        model1.train()
        model2.train()
        feature_fusion_module.train()

        epoch_loss_dict = {'ssl_total': 0, 'supervised': 0, 'kd': 0, 'pseudo': 0, 'consistency': 0}
        epoch_contrastive_loss = 0

        for counter, sample in enumerate(train_loader):
            x1, x2, y_batch = sample['img1'].cuda(), sample['img2'].cuda(), sample['label'].cuda().long()

            with torch.cuda.amp.autocast():
                logits1, feature1 = model1(x1, need_feature=True, mapping=True)
                logits2, feature2 = model2(x2, need_feature=True, mapping=True)

                # Dynamic pseudo-label threshold
                with torch.no_grad():
                    unlabeled_logits1 = logits1[args.labeled_bs:]
                    unlabeled_logits2 = logits2[args.labeled_bs:]
                    if unlabeled_logits1.size(0) > 0:
                        agreement_rate = (unlabeled_logits1.argmax(dim=1) == unlabeled_logits2.argmax(dim=1)).float().mean().item()
                    else:
                        agreement_rate = 0.8
                current_threshold = threshold_controller.update_threshold(agreement_rate, epoch, args.epochs)

                enhanced_loss, loss_dict = ssl_framework.compute_enhanced_ssl_loss(
                    logits1, feature1, logits2, feature2, y_batch, epoch, args, pseudo_threshold=current_threshold
                )

                # Pseudo-label for contrastive loss
                logits_soft1 = torch.softmax(logits1, dim=1)
                logits_soft2 = torch.softmax(logits2, dim=1)

                pseudo_idx1 = (torch.max(logits_soft1[args.labeled_bs:], dim=1)[0] > current_threshold).long()
                pseudo_idx2 = (torch.max(logits_soft2[args.labeled_bs:], dim=1)[0] > current_threshold).long()

                pseudo_outputs1 = torch.argmax(logits_soft1[args.labeled_bs:].detach(), dim=1, keepdim=False)
                pseudo_outputs2 = torch.argmax(logits_soft2[args.labeled_bs:].detach(), dim=1, keepdim=False)

                pseudo_labels_confidence = torch.full_like(y_batch, -1)
                pseudo_labels_confidence[:args.labeled_bs] = y_batch[:args.labeled_bs]

                agree_mask = (pseudo_idx1 == 1) & (pseudo_idx2 == 1) & (pseudo_outputs1 == pseudo_outputs2)
                if agree_mask.any():
                    pseudo_labels_confidence[args.labeled_bs:][agree_mask] = pseudo_outputs1[agree_mask]

                contrastive_loss = simple_instance_contrastive_loss(feature1, feature2, pseudo_labels_confidence)

                total_loss = enhanced_loss + 0.2 * contrastive_loss

            optimizer1.zero_grad()
            optimizer2.zero_grad()
            fusion_optimizer.zero_grad()

            scaler.scale(total_loss).backward()

            scaler.step(optimizer1)
            scaler.step(optimizer2)
            scaler.step(fusion_optimizer)
            scaler.update()

            epoch_loss_dict['ssl_total'] += enhanced_loss.item()
            for key in loss_dict:
                epoch_loss_dict[key] += loss_dict[key]
            epoch_contrastive_loss += contrastive_loss.item() if isinstance(contrastive_loss, torch.Tensor) else contrastive_loss

        scheduler1.step()
        scheduler2.step()
        fusion_scheduler.step()

        if epoch % 20 == 0:
            avg_ssl = epoch_loss_dict['ssl_total'] / (counter + 1)
            avg_sup = epoch_loss_dict['supervised'] / (counter + 1)
            avg_kd = epoch_loss_dict['kd'] / (counter + 1)
            avg_pseudo = epoch_loss_dict['pseudo'] / (counter + 1)
            avg_cons = epoch_loss_dict['consistency'] / (counter + 1)
            avg_cont = epoch_contrastive_loss / (counter + 1)
            l.info(
                f"R{round_num+1} E{epoch}: Total={avg_ssl+avg_cont:.4f} "
                f"[SSL={avg_ssl:.4f} (Sup:{avg_sup:.2f}, KD:{avg_kd:.2f}, "
                f"Pseudo:{avg_pseudo:.2f}, Cons:{avg_cons:.2f}) "
                f"| Contrastive={avg_cont:.4f}] Thr={current_threshold:.2f}"
            )

        # Validation
        model1.eval()
        model2.eval()
        with torch.no_grad():
            pred_all, gt_all, probs_all = [], [], []
            val_loss = 0
            for sample in validation_loader:
                x_batch, y_batch = sample['img'].cuda(), sample['label'].cuda().long()
                logits1 = model1(x_batch)
                logits2 = model2(x_batch)
                logits = (logits1 + logits2) / 2
                probs = F.softmax(logits, dim=1)

                val_loss += F.cross_entropy(logits, y_batch).item()

                gt_all.append(y_batch.cpu())
                pred_all.append(logits.argmax(dim=1).cpu())
                probs_all.append(probs.cpu())

            val_loss /= len(validation_loader)

        y_true = torch.cat(gt_all).numpy()
        y_pred = torch.cat(pred_all).numpy()
        y_probs = torch.cat(probs_all).numpy()

        val_accuracy = metrics.accuracy_score(y_true, y_pred)
        val_f1 = metrics.f1_score(y_true, y_pred, average='macro')
        val_precision = metrics.precision_score(y_true, y_pred, average='macro', zero_division=0)
        val_recall = metrics.recall_score(y_true, y_pred, average='macro')

        val_auc = 0
        try:
            y_true_bin = label_binarize(y_true, classes=range(args.num_class))
            val_auc = metrics.roc_auc_score(y_true_bin, y_probs, average='macro', multi_class='ovr')
        except ValueError:
            val_auc = 0

        if val_accuracy > max_val_accuracy:
            max_val_accuracy = val_accuracy
            best_model1 = copy.deepcopy(model1)
            best_model2 = copy.deepcopy(model2)
            best_val_results = {
                'accuracy': val_accuracy,
                'f1': val_f1,
                'precision': val_precision,
                'recall': val_recall,
                'auc': val_auc,
                'epoch': epoch,
            }

        if args.early_stopping:
            if val_loss < best_val_loss - args.min_delta:
                best_val_loss = val_loss
                early_stopping_counter = 0
                l.info(f"Validation loss improved to {val_loss:.4f} at epoch {epoch}")
            else:
                early_stopping_counter += 1
                if early_stopping_counter >= args.patience:
                    l.info(f"Early stopping after {args.patience} epochs without improvement")
                    early_stop = True

    l.info(f"Best Validation Results (Round {round_num + 1}):")
    for metric in ['epoch', 'accuracy', 'f1', 'precision', 'recall', 'auc']:
        l.info(f"  {metric.capitalize()}: {best_val_results[metric]:.4f}" if metric != 'epoch' else f"  Best Epoch: {best_val_results[epoch]}")

    # Testing
    best_model1.eval()
    best_model2.eval()
    with torch.no_grad():
        pred_all, gt_all, probs_all, all_features = [], [], [], []

        for sample in test_loader:
            x_batch, y_batch = sample['img'].cuda(), sample['label'].cuda()

            logits1, feat1 = best_model1(x_batch, True, True)
            logits2, feat2 = best_model2(x_batch, True, True)
            logits = (logits1 + logits2) / 2

            gt_all.append(y_batch.cpu())
            pred_all.append(logits.argmax(dim=1).cpu())
            probs_all.append(F.softmax(logits, dim=1).cpu())
            all_features.append(((feat1 + feat2) / 2).cpu())

        y_true = torch.cat(gt_all).numpy()
        y_pred = torch.cat(pred_all).numpy()
        y_probs = torch.cat(probs_all).numpy()
        features_np = torch.cat(all_features, dim=0).numpy()

        test_accuracy = metrics.accuracy_score(y_true, y_pred)
        f1 = metrics.f1_score(y_true, y_pred, average='macro')
        precision = metrics.precision_score(y_true, y_pred, average='macro', zero_division=0)
        recall = metrics.recall_score(y_true, y_pred, average='macro')

        try:
            y_true_bin = label_binarize(y_true, classes=range(args.num_class))
            auc = metrics.roc_auc_score(y_true_bin, y_probs, average='macro', multi_class='ovr')
            l.info(f"Round {round_num + 1}: Test Acc={test_accuracy:.4f}, F1={f1:.4f}, Precision={precision:.4f}, Recall={recall:.4f}, AUC={auc:.4f}")
        except ValueError as e:
            l.info(f"AUC failed: {e}. Test Acc={test_accuracy:.4f}, F1={f1:.4f}")

    try:
        tsne_path = f"runs/tsne_round_{round_num + 1}.png"
        visualize_tsne(features_np, y_true, args.num_class, tsne_path)
        l.info(f"t-SNE saved to {tsne_path}")
    except Exception as e:
        l.info(f"t-SNE failed: {e}")

    return best_model1, best_model2

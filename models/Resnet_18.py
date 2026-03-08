"""
ResNet-18 从零实现 + MixUp 数据增强

本文件包含:
- BasicBlock: ResNet-18 的基础残差块
- ResNet18_FromScratch: 从零实现的 ResNet-18
- Trainer: 训练器，支持 MixUp
"""

import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from torch.cuda.amp import GradScaler, autocast
import matplotlib.pyplot as plt
import copy
import time
import pandas as pd
import json
from datetime import datetime

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


seed_everything(42)


# ============================================================
# ResNet-18 网络结构
# ============================================================

class BasicBlock(nn.Module):
    """残差块 - ResNet-18/34 的基本构建单元"""
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super(BasicBlock, self).__init__()
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        # ★ Shortcut: 当 stride≠1 或通道数变化时，需要 1x1 卷积调整
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        # ★ 残差连接: 主路 + 捷径
        out += self.shortcut(identity)
        out = self.relu(out)
        
        return out


class ResNet18_FromScratch(nn.Module):
    """从零实现的 ResNet-18"""
    
    def __init__(self, num_classes=6):
        super(ResNet18_FromScratch, self).__init__()
        
        self.in_channels = 64
        
        # Stem: [b, 3, 224, 224] -> [b, 64, 56, 56]
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # Stages: 4个阶段，每阶段2个BasicBlock
        self.layer1 = self._make_layer(64, blocks=2, stride=1)   # [64, 56, 56]
        self.layer2 = self._make_layer(128, blocks=2, stride=2)  # [128, 28, 28]
        self.layer3 = self._make_layer(256, blocks=2, stride=2)  # [256, 14, 14]
        self.layer4 = self._make_layer(512, blocks=2, stride=2)  # [512, 7, 7]
        
        # Head: 全局池化 + 全连接
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)
        
        # ★ 权重初始化 (从零训练必须)
        self._init_weights()

    def _make_layer(self, out_channels, blocks, stride):
        layers = []
        layers.append(BasicBlock(self.in_channels, out_channels, stride))
        self.in_channels = out_channels
        for _ in range(1, blocks):
            layers.append(BasicBlock(out_channels, out_channels, stride=1))
        return nn.Sequential(*layers)

    def _init_weights(self):
        """Kaiming 初始化"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        
        return x


# ============================================================
# MixUp 数据增强
# ============================================================

def mixup_data(x, y, alpha=1.0, device='cuda'):
    """
    ★ MixUp: 图像混合
    mixed_x = λ * x_i + (1-λ) * x_j
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    batch_size = x.size()[0]
    index = torch.randperm(batch_size).to(device)
    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """
    ★ MixUp: 损失计算
    loss = λ * CE(pred, y_a) + (1-λ) * CE(pred, y_b)
    """
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# ============================================================
# 数据加载
# ============================================================

def resolve_dataset_path(dataset_path=None):
    candidates = []
    if dataset_path:
        candidates.append(dataset_path)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    candidates.append(os.path.join(base_dir, '..', 'dataset-resized'))
    candidates.append(os.path.join(base_dir, 'dataset-resized'))
    for candidate in candidates:
        if candidate and os.path.isdir(candidate):
            return candidate
    raise FileNotFoundError(f"dataset-resized not found. Tried: {candidates}")


def get_dataloaders(batch_size=32, dataset_path=None):
    norm_mean = [0.485, 0.456, 0.406]
    norm_std = [0.229, 0.224, 0.225]

    data_transforms = {
        'train': transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(norm_mean, norm_std)
        ]),
        'val': transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(norm_mean, norm_std)
        ]),
    }

    dataset_path = resolve_dataset_path(dataset_path)
    full_dataset = datasets.ImageFolder(dataset_path)
    classes = full_dataset.classes
    num_data = len(full_dataset)
    
    indices = list(range(num_data))
    np.random.shuffle(indices)
    split = int(0.8 * num_data)
    train_idx, val_idx = indices[:split], indices[split:]

    train_ds = datasets.ImageFolder(dataset_path, transform=data_transforms['train'])
    val_ds = datasets.ImageFolder(dataset_path, transform=data_transforms['val'])

    train_loader = DataLoader(Subset(train_ds, train_idx), batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(Subset(val_ds, val_idx), batch_size=batch_size, shuffle=False, num_workers=0)

    return train_loader, val_loader, classes


# ============================================================
# 训练器
# ============================================================

class Trainer:
    def __init__(self, model, train_loader, val_loader, criterion, optimizer, scheduler, device, exp_dir=None, config=None):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.use_amp = device.type == "cuda"
        self.scaler = GradScaler(enabled=self.use_amp)
        self.exp_dir = exp_dir
        self.config = config or {}

        self.history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'lr': []}
        self.train_log = []
        self.best_model_wts = copy.deepcopy(model.state_dict())
        self.best_acc = 0.0
        self.best_epoch = 0
        self.max_epochs = None

    def train_epoch(self, use_mixup=True):
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for inputs, labels in self.train_loader:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()

            # ★ MixUp 训练
            if use_mixup:
                inputs, targets_a, targets_b, lam = mixup_data(inputs, labels, alpha=1.0, device=self.device)
                with autocast(enabled=self.use_amp):
                    outputs = self.model(inputs)
                    loss = mixup_criterion(self.criterion, outputs, targets_a, targets_b, lam)
            else:
                with autocast(enabled=self.use_amp):
                    outputs = self.model(inputs)
                    loss = self.criterion(outputs, labels)

            if self.use_amp:
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                self.optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)

            if use_mixup:
                correct += (lam * preds.eq(targets_a).sum().float() + (1 - lam) * preds.eq(targets_b).sum().float()).item()
            else:
                correct += torch.sum(preds == labels.data).item()
            total += inputs.size(0)

        epoch_loss = running_loss / total
        epoch_acc = correct / total
        current_lr = self.optimizer.param_groups[0]['lr']
        self.history['lr'].append(current_lr)
        return epoch_loss, epoch_acc, current_lr

    def validate_epoch(self):
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels in self.val_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                running_loss += loss.item() * inputs.size(0)
                _, preds = torch.max(outputs, 1)
                correct += torch.sum(preds == labels.data).item()
                total += inputs.size(0)
        return running_loss / total, correct / total

    def fit(self, epochs=50, use_mixup=False):
        since = time.time()
        self.max_epochs = int(epochs)

        for epoch in range(self.max_epochs):
            train_loss, train_acc, current_lr = self.train_epoch(use_mixup)
            val_loss, val_acc = self.validate_epoch()
            self.scheduler.step()

            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)

            is_best = val_acc > self.best_acc
            log_entry = {
                'epoch': epoch + 1,
                'train_loss': round(train_loss, 4), 'train_acc': round(train_acc, 4),
                'val_loss': round(val_loss, 4), 'val_acc': round(val_acc, 4),
                'lr': round(current_lr, 8),
                'is_best': is_best
            }
            self.train_log.append(log_entry)

            if is_best:
                self.best_acc = val_acc
                self.best_epoch = epoch + 1
                self.best_model_wts = copy.deepcopy(self.model.state_dict())
                if self.exp_dir:
                    torch.save(self.model.state_dict(), os.path.join(self.exp_dir, "models", 'best_garbage_model_temp.pth'))

            best_mark = " *" if is_best else ""
            print(f"Epoch {epoch + 1}/{self.max_epochs} | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | LR: {current_lr:.8f}{best_mark}")

        time_elapsed = time.time() - since
        self.model.load_state_dict(self.best_model_wts)
        if self.exp_dir:
            self.save_training_results(time_elapsed)
        return self.model, self.history

    def save_training_results(self, time_elapsed):
        pd.DataFrame(self.train_log).to_csv(os.path.join(self.exp_dir, "training_log.csv"), index=False, encoding='utf-8')
        history_data = {
            'history': self.history,
            'best_acc': float(self.best_acc),
            'best_epoch': self.best_epoch,
            'total_training_time': float(time_elapsed),
            'device': str(self.device),
            'num_training_samples': len(self.train_loader.dataset),
            'num_validation_samples': len(self.val_loader.dataset)
        }
        with open(os.path.join(self.exp_dir, "training_history.json"), 'w', encoding='utf-8') as f:
            json.dump(history_data, f, ensure_ascii=False, indent=4)
        torch.save(self.best_model_wts, os.path.join(self.exp_dir, "models", 'best_garbage_model_final.pth'))
        config = dict(self.config)
        config.update({
            'batch_size': self.train_loader.batch_size,
            'max_epochs': self.max_epochs,
            'best_acc': float(self.best_acc),
            'best_epoch': self.best_epoch,
            'seed': 42,
        })
        with open(os.path.join(self.exp_dir, "experiment_config.json"), 'w', encoding='utf-8') as f:
            json.dump(config, f, ensure_ascii=False, indent=4)
        self.plot_and_save_history()

    def plot_and_save_history(self):
        acc = self.history['train_acc']
        val_acc = self.history['val_acc']
        loss = self.history['train_loss']
        val_loss = self.history['val_loss']
        lr = self.history['lr']
        epochs = range(1, len(acc) + 1)

        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 15))

        ax1.plot(epochs, acc, 'b-', label='Training Acc', linewidth=2)
        ax1.plot(epochs, val_acc, 'r-', label='Validation Acc', linewidth=2)
        ax1.axvline(x=self.best_epoch, color='green', linestyle='--', label=f'Best Epoch ({self.best_epoch})')
        ax1.set_title('Accuracy Curve', fontsize=14)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        ax2.plot(epochs, loss, 'b-', label='Training Loss', linewidth=2)
        ax2.plot(epochs, val_loss, 'r-', label='Validation Loss', linewidth=2)
        ax2.axvline(x=self.best_epoch, color='green', linestyle='--', label=f'Best Epoch ({self.best_epoch})')
        ax2.set_title('Loss Curve', fontsize=14)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        ax3.plot(epochs, lr, 'g-', label='Learning Rate', linewidth=2)
        ax3.set_title('Learning Rate Curve', fontsize=14)
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Learning Rate')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        plt.tight_layout()
        if self.exp_dir:
            plt.savefig(os.path.join(self.exp_dir, "training_curves.png"), dpi=300, bbox_inches='tight')
        plt.show()


# ============================================================
# 主程序
# ============================================================

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--from-scratch", action="store_true")
    parser.add_argument("--mixup", action="store_true")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--dataset", type=str, default=None)
    args = parser.parse_args()

    train_loader, val_loader, classes = get_dataloaders(batch_size=args.batch_size, dataset_path=args.dataset)

    if args.from_scratch:
        exp_root = "scratch_training_results"
        model = ResNet18_FromScratch(num_classes=len(classes))
        base_lr = 1e-3 if args.lr is None else float(args.lr)
        model_name = "ResNet18_FromScratch"
        pretrained = False
    else:
        exp_root = "baseline_training_results"
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, len(classes))
        base_lr = 1e-4 if args.lr is None else float(args.lr)
        model_name = "ResNet18_Pretrained"
        pretrained = True

    exp_name = f"garbage_baseline_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    exp_dir = os.path.join(exp_root, exp_name)
    os.makedirs(exp_dir, exist_ok=True)
    os.makedirs(os.path.join(exp_dir, "models"), exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=base_lr, weight_decay=1e-2)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(args.epochs))

    config = {
        'experiment': 'Baseline',
        'model': model_name,
        'pretrained': pretrained,
        'use_mixup': bool(args.mixup),
        'mixup_alpha': 1.0 if args.mixup else 0.0,
        'noise_augmentation': 'Disabled',
        'optimizer': 'AdamW',
        'initial_lr': base_lr,
        'weight_decay': 1e-2,
        'scheduler': 'CosineAnnealingLR',
    }

    trainer = Trainer(model, train_loader, val_loader, criterion, optimizer, scheduler, device, exp_dir=exp_dir, config=config)
    trainer.fit(epochs=int(args.epochs), use_mixup=bool(args.mixup))

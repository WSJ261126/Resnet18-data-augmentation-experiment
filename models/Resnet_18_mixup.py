"""
ResNet-18 + MixUp 数据增强实验

本文件包含:
- MixUp 核心函数
- 高斯噪声增强
- 完整训练流程

实验结果: TrashNet 上达到 95.85% 验证准确率
"""

import random
import os
import numpy as np
import torch
import json
from datetime import datetime
import pandas as pd
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset
from torch.cuda.amp import GradScaler, autocast
import time
import copy
import matplotlib.pyplot as plt


def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


seed_everything(seed=42)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


# ============================================================
# ★ MixUp 核心函数
# ============================================================

def mixup_data(x, y, alpha=1.0, device='cuda'):
    """
    MixUp 图像混合:
    - 从 Beta 分布采样混合比例 λ
    - mixed_x = λ * x_i + (1-λ) * x_j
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
    MixUp 损失:
    loss = λ * CE(pred, y_a) + (1-λ) * CE(pred, y_b)
    """
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# ============================================================
# 训练器
# ============================================================

class EarlyStopping:
    """早停机制"""
    def __init__(self, patience=10, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0


class Trainer:
    def __init__(self, model, train_loader, val_loader, criterion, optimizer, scheduler, device, patience=10, exp_dir=None, use_noise=False):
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
        self.use_noise = bool(use_noise)
        self.max_epochs = None

        self.early_stopping = EarlyStopping(patience=patience)
        self.history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'lr': []}
        self.best_model_wts = copy.deepcopy(model.state_dict())
        self.best_acc = 0.0
        self.best_epoch = 0
        self.train_log = []

    def train_epoch(self, use_mixup=False):
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for inputs, labels in self.train_loader:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()

            # ★ MixUp 训练逻辑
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
                is_correct = (lam * preds.eq(targets_a).float() + (1 - lam) * preds.eq(targets_b).float())
                correct += is_correct.sum().item()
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
                correct += torch.sum(preds == labels.data)
                total += inputs.size(0)

        epoch_loss = running_loss / total
        epoch_acc = correct.double() / total
        return epoch_loss, epoch_acc.item()

    def fit(self, num_epochs=10, use_mixup=False):
        since = time.time()
        self.max_epochs = int(num_epochs)
        print(f"Start training (MixUp={use_mixup}), Epochs: {num_epochs}")

        for epoch in range(num_epochs):
            train_loss, train_acc, current_lr = self.train_epoch(use_mixup=use_mixup)
            val_loss, val_acc = self.validate_epoch()

            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)

            self.scheduler.step()

            log_entry = {
                'epoch': epoch + 1,
                'train_loss': round(train_loss, 4), 'train_acc': round(train_acc, 4),
                'val_loss': round(val_loss, 4), 'val_acc': round(val_acc, 4),
                'lr': round(current_lr, 8),
                'is_best': val_acc > self.best_acc
            }
            self.train_log.append(log_entry)

            best_mark = " *" if val_acc > self.best_acc else ""
            print(f"Epoch {epoch + 1}/{num_epochs} | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | LR: {current_lr:.8f}{best_mark}")

            if val_acc > self.best_acc:
                self.best_acc = val_acc
                self.best_epoch = epoch + 1
                self.best_model_wts = copy.deepcopy(self.model.state_dict())
                if self.exp_dir:
                    torch.save(self.model.state_dict(), os.path.join(self.exp_dir, "models", 'best_garbage_model_temp.pth'))

            # ★ 早停已禁用，完整训练 80 轮

        time_elapsed = time.time() - since
        print(f'Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
        print(f'Best Val Acc: {self.best_acc:.4f} (Epoch {self.best_epoch})')

        self.model.load_state_dict(self.best_model_wts)
        if self.exp_dir:
            self.save_training_results(time_elapsed, use_mixup)
        return self.model, self.history

    def save_training_results(self, time_elapsed, use_mixup):
        pd.DataFrame(self.train_log).to_csv(os.path.join(self.exp_dir, "training_log.csv"), index=False)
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
        config = {
            'experiment': 'Experiment E (MixUp Only)',
            'use_mixup': use_mixup,
            'mixup_alpha': 1.0,
            'noise_augmentation': 'Enabled' if self.use_noise else 'Disabled',
            'model': 'ResNet18',
            'batch_size': self.train_loader.batch_size,
            'max_epochs': self.max_epochs,
            'best_acc': float(self.best_acc),
            'best_epoch': self.best_epoch
        }
        with open(os.path.join(self.exp_dir, "experiment_config.json"), 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=4)
        self.plot_and_save_history()

    def plot_and_save_history(self):
        acc = self.history['train_acc']
        val_acc = self.history['val_acc']
        loss = self.history['train_loss']
        val_loss = self.history['val_loss']
        lr = self.history['lr']
        epochs = range(1, len(acc) + 1)

        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 15))

        ax1.plot(epochs, acc, 'b-', label='Training Acc')
        ax1.plot(epochs, val_acc, 'r-', label='Validation Acc')
        ax1.axvline(x=self.best_epoch, color='green', linestyle='--', label=f'Best ({self.best_epoch})')
        ax1.set_title(f'Accuracy (Best: {self.best_acc:.4f})')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        ax2.plot(epochs, loss, 'b-', label='Training Loss')
        ax2.plot(epochs, val_loss, 'r-', label='Validation Loss')
        ax2.set_title('Loss')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        ax3.plot(epochs, lr, 'g-', label='Learning Rate')
        ax3.set_title('Learning Rate')
        ax3.grid(True, alpha=0.3)

        plt.tight_layout()
        if self.exp_dir:
            plt.savefig(os.path.join(self.exp_dir, "training_curves.png"), dpi=300)
        plt.show()


# ============================================================
# ★ 高斯噪声增强
# ============================================================

class AddGaussianNoise:
    """添加高斯噪声"""
    def __init__(self, mean=0.0, std=0.02):
        self.mean = mean
        self.std = std

    def __call__(self, img):
        tensor = transforms.ToTensor()(img)
        noise = torch.randn_like(tensor) * self.std + self.mean
        noisy_tensor = torch.clamp(tensor + noise, 0.0, 1.0)
        return transforms.ToPILImage()(noisy_tensor)


# ============================================================
# 数据加载
# ============================================================

def get_dataloaders(use_noise=False):
    train_transforms = [
        transforms.Resize((256, 256)),
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(p=0.5),
    ]
    if use_noise:
        train_transforms.append(AddGaussianNoise(mean=0.0, std=0.02))
    train_transforms += [
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]
    data_transforms = {
        'train': transforms.Compose(train_transforms),
        'val': transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    dataset_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'dataset-resized')
    train_full = datasets.ImageFolder(dataset_path, transform=data_transforms['train'])
    val_full = datasets.ImageFolder(dataset_path, transform=data_transforms['val'])

    num_data = len(train_full)
    indices = list(range(num_data))
    np.random.shuffle(indices)
    split = int(0.8 * num_data)
    train_idx = indices[:split]
    val_idx = indices[split:]

    train_dataset = Subset(train_full, train_idx)
    val_dataset = Subset(val_full, val_idx)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2)

    classes = train_full.classes
    print(f"Dataset loaded! Classes: {len(classes)} | Train: {len(train_dataset)} | Val: {len(val_dataset)}")
    return train_loader, val_loader, classes


def get_model(num_classes):
    """加载预训练 ResNet-18"""
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


# ============================================================
# 主程序
# ============================================================

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--noise", action="store_true")
    parser.add_argument("--epochs", type=int, default=80)
    args = parser.parse_args()

    exp_root = "mixup_noise_training_results" if args.noise else "mixup_training_results"
    EXP_NAME = f"garbage_Exp_E_MixUp_NoES_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    EXP_DIR = os.path.join(exp_root, EXP_NAME)
    os.makedirs(EXP_DIR, exist_ok=True)
    os.makedirs(os.path.join(EXP_DIR, "models"), exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Experiment E (MixUp + No EarlyStopping) | Save to: {EXP_DIR}")

    train_loader, val_loader, classes = get_dataloaders(use_noise=args.noise)
    model = get_model(len(classes))
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)

    MAX_EPOCHS = int(args.epochs)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS)

    trainer = Trainer(model, train_loader, val_loader, criterion, optimizer, scheduler, device,
                      patience=10, exp_dir=EXP_DIR, use_noise=args.noise)

    # ★ 开启 MixUp
    trainer.fit(num_epochs=MAX_EPOCHS, use_mixup=True)

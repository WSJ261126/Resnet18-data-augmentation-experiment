"""
实验结果对比分析脚本
====================
自动读取三组实验的训练记录，在一张图上对比：
  - Exp 1: 高斯噪声 + EarlyStopping（15 轮）
  - Exp 2: 高斯噪声（80 轮完整训练）
  - Exp 3: MixUp（80 轮）

运行方式：
    python compare_experiments.py

输出：
    experiment_comparison.png  —  三组实验对比图（Val Acc + Val Loss）
"""

import os
import json
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np

# ==========================================
# 中文字体配置
# ==========================================
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
mpl.rcParams['font.family'] = 'sans-serif'

# ==========================================
# 实验配置（名称 + 结果目录路径 + 显示颜色）
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def resolve_history_path(results_root, preferred_filename=None):
    root = os.path.join(BASE_DIR, results_root)
    if not os.path.isdir(root):
        return None

    run_dirs = []
    for name in os.listdir(root):
        full = os.path.join(root, name)
        if os.path.isdir(full):
            run_dirs.append(full)
    if not run_dirs:
        return None

    latest_dir = max(run_dirs, key=lambda p: os.path.getmtime(p))
    if preferred_filename:
        preferred = os.path.join(latest_dir, preferred_filename)
        if os.path.exists(preferred):
            return preferred

    json_path = os.path.join(latest_dir, "training_history.json")
    if os.path.exists(json_path):
        return json_path
    csv_path = os.path.join(latest_dir, "training_log.csv")
    if os.path.exists(csv_path):
        return csv_path
    return None


EXPERIMENTS = [
    {
        'name': 'Exp 1: 高斯噪声 + EarlyStopping',
        'name_en': 'Gaussian Noise + EarlyStopping',
        'results_root': 'earlystopping_training_results',
        'color': '#E74C3C',   # 红
        'linestyle': '--',
    },
    {
        'name': 'Exp 2: 高斯噪声（完整80轮）',
        'name_en': 'Gaussian Noise (80 epochs)',
        'results_root': 'GUSS_training_results',
        'color': '#3498DB',   # 蓝
        'linestyle': '-.',
    },
    {
        'name': 'Exp 3: MixUp（α=1.0）',
        'name_en': 'MixUp (α=1.0)',
        'results_root': 'mixup_training_results',
        'color': '#2ECC71',   # 绿
        'linestyle': '-',
    },
]


def load_history(exp):
    """加载实验历史数据，兼容 JSON 和 CSV 两种格式"""
    path = exp.get('history_path') or resolve_history_path(exp['results_root'])
    if not path or not os.path.exists(path):
        print(f"⚠️  找不到文件: {path}")
        return None

    if path.endswith('.json'):
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        history = data.get('history', data)
        best_acc = data.get('best_acc', max(history['val_acc']))
        best_epoch = data.get('best_epoch', int(np.argmax(history['val_acc'])) + 1)
        return {
            'val_acc': history['val_acc'],
            'val_loss': history['val_loss'],
            'train_acc': history['train_acc'],
            'train_loss': history['train_loss'],
            'best_acc': best_acc,
            'best_epoch': best_epoch,
        }

    elif path.endswith('.csv'):
        import csv
        val_acc, val_loss, train_acc, train_loss = [], [], [], []
        with open(path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                train_loss.append(float(row['train_loss']))
                train_acc.append(float(row['train_acc']))
                val_loss.append(float(row['val_loss']))
                val_acc.append(float(row['val_acc']))
        best_acc = max(val_acc)
        best_epoch = int(np.argmax(val_acc)) + 1
        return {
            'val_acc': val_acc,
            'val_loss': val_loss,
            'train_acc': train_acc,
            'train_loss': train_loss,
            'best_acc': best_acc,
            'best_epoch': best_epoch,
        }

    return None


def plot_comparison(save_path=None):
    """绘制三组实验的对比图（Val Acc + Val Loss）"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('ResNet-18 数据增强实验对比（TrashNet 垃圾分类）',
                 fontsize=16, fontweight='bold')

    print("=" * 60)
    print(f"{'实验':<30} {'最佳 Val Acc':>12} {'最佳 Epoch':>10}")
    print("=" * 60)

    for exp in EXPERIMENTS:
        history = load_history(exp)
        if history is None:
            continue

        epochs = range(1, len(history['val_acc']) + 1)
        label = f"{exp['name']}  (Best: {history['best_acc']:.4f} @ Ep{history['best_epoch']})"

        # 验证集准确率曲线
        ax1.plot(epochs, history['val_acc'],
                 color=exp['color'], linestyle=exp['linestyle'],
                 linewidth=2, label=label)
        ax1.scatter(history['best_epoch'], history['best_acc'],
                    color=exp['color'], s=80, zorder=5)

        # 验证集损失曲线
        ax2.plot(epochs, history['val_loss'],
                 color=exp['color'], linestyle=exp['linestyle'],
                 linewidth=2, label=exp['name'])

        print(f"{exp['name']:<30} {history['best_acc']:>12.4f} {history['best_epoch']:>10}")

    print("=" * 60)

    # 图 1：Val Accuracy
    ax1.set_title('Validation Accuracy', fontsize=14)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend(fontsize=9, loc='lower right')
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0.6, 1.0)

    # 图 2：Val Loss
    ax2.set_title('Validation Loss', fontsize=14)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend(fontsize=9, loc='upper right')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\n📊 对比图已保存: {save_path}")

    plt.show()
    plt.close()


if __name__ == '__main__':
    save_path = os.path.join(BASE_DIR, 'experiment_comparison.png')
    plot_comparison(save_path=save_path)

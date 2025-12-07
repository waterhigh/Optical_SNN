# -*- coding: utf-8 -*-
# nohup python train.py > pathmnist_small_T6.log 2>&1 &
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import medmnist
from medmnist import INFO
import os
import argparse
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score
from spikingjelly.activation_based import functional
from SNN_main_demo_small import OECNN   


def main():
    parser = argparse.ArgumentParser(description='Train Physics-Correct OECNN on MedMNIST')
    parser.add_argument('--data', type=str, default='pathmnist',
                        choices=['bloodmnist', 'pathmnist', 'organmnist_axial', 'dermamnist', 'tissuemnist'])
    parser.add_argument('--bs', type=int, default=256, help='batch size (推荐 256+)')
    parser.add_argument('--lr', type=float, default=1e-3, help='initial learning rate')
    parser.add_argument('--epochs', type=int, default=400, help='训练轮数 (200足够，400也行但过拟合)')
    parser.add_argument('--T', type=int, default=6, help='SNN 时间步数')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    DATA_ROOT = '/root/zhihuieye/link2data/gyc_SV/optical/MedMNIST_code_op/op/medmnist'
    data_flag = args.data.lower()
    info = INFO[data_flag]
    n_classes = len(info['label'])
    DataClass = getattr(medmnist, info['python_class'])

    print("="*70)
    print(f"Dataset: {info['description']} ({data_flag})")
    print(f"Classes: {n_classes} | Time steps: {args.T} | Batch size: {args.bs}")
    print("="*70)

    # ==================== 数据增强（对医学图像极重要！）===================
    train_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.RandomResizedCrop(size=28, scale=(0.9, 1.0)),  # 轻微缩放
        transforms.ToTensor(),
    ])

    test_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
    ])

    train_dataset = DataClass(root=DATA_ROOT, split='train', transform=train_transform, download=True)
    val_dataset   = DataClass(root=DATA_ROOT, split='val',   transform=test_transform, download=True)
    test_dataset  = DataClass(root=DATA_ROOT, split='test',  transform=test_transform, download=True)

    train_loader = DataLoader(train_dataset, batch_size=args.bs, shuffle=True, num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_dataset,   batch_size=args.bs, shuffle=False, num_workers=4, pin_memory=True)
    test_loader  = DataLoader(test_dataset,  batch_size=args.bs, shuffle=False, num_workers=4, pin_memory=True)

    # ==================== 模型初始化（关键修改！）===================
    model = OECNN(num_classes=n_classes, T=args.T).to(device)  # 不要传 mode 和旧参数！

    # SNN 专用优化器设置
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0.0
    save_path = f'OECNN_{data_flag}_T{args.T}_best_small.pth'

    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.squeeze().long().to(device, non_blocking=True)

            optimizer.zero_grad()
            outputs = model(images)           # [B, n_classes]
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            functional.reset_net(model)
            train_loss += loss.item()

        scheduler.step()

        # ==================== 验证阶段（推荐用 val set）===================
        model.eval()
        all_preds = []
        all_labels = []
        all_probs = []

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.squeeze().long()

                outputs = model(images)
                probs = F.softmax(outputs, dim=1)

                all_probs.append(probs.cpu().numpy())
                all_preds.append(probs.argmax(1).cpu().numpy())
                all_labels.append(labels.numpy())
                functional.reset_net(model)
                
        y_true = np.concatenate(all_labels)
        y_pred = np.concatenate(all_preds)
        y_prob = np.concatenate(all_probs)

        acc = accuracy_score(y_true, y_pred) * 100
        try:
            auc = roc_auc_score(y_true, y_prob, multi_class='ovr', average='macro')
        except:
            auc = 0.0

        print(f"Epoch [{epoch+1:3d}/{args.epochs}] "
              f"Loss: {train_loss/len(train_loader):.4f} | "
              f"Val Acc: {acc:.3f}% | Val AUC: {auc:.4f} | "
              f"w0={model.optical.w0.item():.3f} | scale={model.optical_scale.item():.3f}")

        if acc > best_acc:
            best_acc = acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'acc': acc,
                'auc': auc,
            }, save_path)
            print(f"    New Best! Acc: {best_acc:.3f}% → Saved")

    # ==================== 最终测试（加载最佳模型）===================
    print("\n" + "="*70)
    print("加载最佳模型进行最终测试...")
    checkpoint = torch.load(save_path)
    model.load_state_dict(checkpoint['model_state_dict'])

    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.squeeze().long()

            outputs = model(images)
            probs = F.softmax(outputs, dim=1)

            all_probs.append(probs.cpu().numpy())
            all_preds.append(probs.argmax(1).cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    y_true = np.concatenate(all_labels)
    y_pred = np.concatenate(all_preds)
    y_prob = np.concatenate(all_probs)

    final_acc = accuracy_score(y_true, y_pred) * 100
    final_auc = roc_auc_score(y_true, y_prob, multi_class='ovr', average='macro')

    print(f"Final Test Result ({data_flag})")
    print(f"Accuracy : {final_acc:.3f}%")
    print(f"AUC (ovr): {final_auc:.4f}")
    print(f"Best Val Acc: {best_acc:.3f}%")
    print(f"Model saved: {save_path}")
    print("="*70)


if __name__ == '__main__':
    main()
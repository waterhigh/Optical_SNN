# -*- coding: utf-8 -*-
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
from sklearn.metrics import roc_auc_score, accuracy_score
from spikingjelly.activation_based import functional 

# 同时导入两个模型
from SNN_main_demo import OECNN   
from Pure_SNN_main_demo import PureSNN

def get_args():
    parser = argparse.ArgumentParser(description='Train OECNN/PureSNN on MedMNIST')
    parser.add_argument('--data', type=str, default='pathmnist', 
                        help='dataset flag: bloodmnist, pathmnist, organmnist_axial, etc.')
    parser.add_argument('--model', type=str, default='pure', choices=['oecnn', 'pure'],
                        help='Choose model: oecnn (Proposed) or pure (Baseline)')
    parser.add_argument('--bs', type=int, default=256, help='batch size')
    parser.add_argument('--lr', type=float, default=0.001, help='learning rate')
    parser.add_argument('--epochs', type=int, default=400, help='number of epochs')
    parser.add_argument('--gpu', type=str, default='0', help='GPU id to use')
    return parser.parse_args()

def main():
    args = get_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    DATA_ROOT = '/root/zhihuieye/link2data/gyc_SV/optical/MedMNIST_code_op/op/medmnist'
    
    # 动态获取数据集信息
    data_flag = args.data.lower()
    if data_flag not in INFO:
        print(f"❌ 错误: 数据集 '{data_flag}' 不存在。")
        return

    info = INFO[data_flag]
    n_classes = len(info['label'])
    DataClass = getattr(medmnist, info['python_class'])
    
    print("="*60)
    print(f"🚀 启动训练任务")
    print(f"   Model:     {args.model.upper()}") # 打印当前跑的是哪个模型
    print(f"   Dataset:   {info['python_class']} ({data_flag})")
    print(f"   BatchSize: {args.bs}")
    print("="*60)

    # 数据预处理
    data_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(degrees=20),
        transforms.ColorJitter(brightness=0.1, contrast=0.1), 
        transforms.ToTensor(),
    ])
    
    test_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
    ])

    # 加载数据
    try:
        train_dataset = DataClass(root=DATA_ROOT, split='train', transform=data_transform, download=True)
        test_dataset = DataClass(root=DATA_ROOT, split='test', transform=test_transform, download=True)
    except Exception as e:
        print(f"\n❌ 数据加载失败: {e}")
        return
    
    train_loader = DataLoader(train_dataset, batch_size=args.bs, shuffle=True, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=args.bs, shuffle=False, num_workers=4)

    # ==================== 模型选择逻辑 ====================
    if args.model == 'oecnn':
        model = OECNN(num_classes=n_classes, T=6).to(device)
        save_path = f'OECNN_{data_flag}_best.pth'
    else:
        model = PureSNN(num_classes=n_classes, T=6).to(device)
        save_path = f'PureSNN_{data_flag}_best.pth'

    # ==================== 优化器设置 (兼容性修改) ====================
    # 只有 OECNN 有物理参数需要保护 (weight_decay=0)，PureSNN 没有
    if hasattr(model, 'optical'):
        params_dict = [
            {'params': [model.optical.w0, model.optical_scale], 'weight_decay': 0.0},
            {'params': [p for n, p in model.named_parameters() if 'optical' not in n], 'weight_decay': 1e-4}
        ]
        optimizer = optim.AdamW(params_dict, lr=args.lr)
    else:
        # PureSNN 正常衰减
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    criterion = nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    best_acc = 0.0
    best_auc = 0.0
    
    for epoch in range(args.epochs):
        # === 训练 ===
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            labels = labels.squeeze().long()
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            functional.reset_net(model)
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            
        train_acc = 100 * train_correct / train_total
        scheduler.step()

        # === 测试 ===
        model.eval()
        y_true_list = []
        y_score_list = []
        
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                labels = labels.squeeze().long()
                
                outputs = model(images)
                functional.reset_net(model)
                
                y_true_list.append(labels.cpu().numpy())
                probs = F.softmax(outputs, dim=1)
                y_score_list.append(probs.cpu().numpy())

        y_true = np.concatenate(y_true_list)
        y_score = np.concatenate(y_score_list)
        pred_labels = np.argmax(y_score, axis=1)
        
        test_acc = 100 * accuracy_score(y_true, pred_labels)
        try:
            test_auc = roc_auc_score(y_true, y_score, multi_class='ovr', average='macro')
        except ValueError:
            test_auc = 0.0 
        
        # ==================== 日志打印 (兼容性修改) ====================
        # 基础日志
        log_msg = (f"Epoch [{epoch+1}/{args.epochs}] "
                   f"Loss: {train_loss/len(train_loader):.4f} | "
                   f"Train: {train_acc:.2f}% | "
                   f"Test: \033[92m{test_acc:.2f}%\033[0m (AUC: {test_auc:.4f})")
        
        # 只有当模型有 optical 属性时，才打印 w0 和 scale
        if hasattr(model, 'optical'):
            log_msg += f" | w0={model.optical.w0.item():.3f} | scale={model.optical_scale.item():.3f}"
            
        print(log_msg)
        
        if test_acc > best_acc:
            best_acc = test_acc
            best_auc = test_auc
            # 只保存权重，减小体积
            torch.save(model.state_dict(), save_path)
            print(f"    🔥 New Best! Acc: {best_acc:.2f}% -> Saved to {save_path}")

    print(f"\n✅ 训练完成。Best Acc: {best_acc:.2f}%")

if __name__ == '__main__':
    main()
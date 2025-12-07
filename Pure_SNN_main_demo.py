# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F
from spikingjelly.activation_based import neuron, functional, surrogate, layer

class PureSNN(nn.Module):
    """
    [Baseline] Pure Spiking Neural Network
    - 移除光学层 (Optical Layer)
    - 移除时序复用机制 (Time-Multiplexing)
    - 仅使用原始图像作为输入 (Direct Coding)
    """
    def __init__(self, num_classes=10, T=8):
        super(PureSNN, self).__init__()
        self.T = T
        self.sim_size = 32

        # ====================== 1. 预处理 ======================
        # 保持与 OECNN 一致的预处理
        self.preprocess = nn.Upsample(
            size=(self.sim_size, self.sim_size),
            mode='bilinear',
            align_corners=True
        )

        # ====================== 2. 输入适配层 ======================
        # OECNN 是 Step-wise BN，这里我们也用 Step-wise BN 以保持公平
        # 输入通道为 1 (只有原图)
        self.step_bns = nn.ModuleList([
            nn.BatchNorm2d(1) for _ in range(self.T)
        ])

        # ====================== 3. SNN 骨干网络 ======================
        # 结构完全复刻 OECNN，唯一的区别是第一层 Conv 的 in_channels
        # OECNN: in_channels=2 (原图+光学)
        # PureSNN: in_channels=1 (仅原图)
        self.backbone = nn.Sequential(
            # [Diff] in_channels = 1
            layer.Conv2d(1, 64, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(64, affine=True),
            neuron.ParametricLIFNode(init_tau=4.0, surrogate_function=surrogate.ATan(), v_reset=0.0),

            layer.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(128, affine=True),
            neuron.ParametricLIFNode(init_tau=4.0, surrogate_function=surrogate.ATan(), v_reset=0.0),
            layer.MaxPool2d(2, 2),  # 16x16

            layer.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(256, affine=True),
            neuron.ParametricLIFNode(init_tau=4.0, surrogate_function=surrogate.ATan(), v_reset=0.0),

            layer.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(256, affine=True),
            neuron.ParametricLIFNode(init_tau=4.0, surrogate_function=surrogate.ATan(), v_reset=0.0),
            layer.MaxPool2d(2, 2),  # 8x8
        )

        # ====================== 4. 分类头 (完全一致) ======================
        self.fc = nn.Linear(256 * 8 * 8, 512)
        self.fc_lif = neuron.ParametricLIFNode(init_tau=4.0, surrogate_function=surrogate.ATan())
        self.dropout = nn.Dropout(p=0.4)
        self.classifier = nn.Linear(512, num_classes)

        # 初始化权重 (保持一致)
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, layer.Conv2d)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # x: [B, 1, 28, 28] or [B, 3, ...] (Handle RGB outside or here)
        
        # 强制转单通道逻辑 (防守性编程)
        if x.shape[1] == 3:
            x = x.mean(dim=1, keepdim=True)
            
        x_raw = self.preprocess(x)  # -> [B, 1, 32, 32]

        seq_inputs = []
        for t in range(self.T):
            # Pure SNN 每个时间步只看原图
            step_input = x_raw 
            
            # 独立 BN (即使是静态图，加上 BN 也有助于梯度传播)
            step_input = self.step_bns[t](step_input)
            
            seq_inputs.append(step_input)

        # [T, B, 1, 32, 32]
        x_seq = torch.stack(seq_inputs, dim=0)

        # SNN 前向
        out_spikes = functional.multi_step_forward(x_seq, self.backbone)

        # 分类
        out = out_spikes.flatten(2) # [T, B, 256*8*8]
        out = self.fc(out)
        out = self.fc_lif(out)
        out = self.dropout(out)
        out = self.classifier(out)

        return out.mean(0)

# 测试代码
if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = PureSNN(num_classes=10, T=8).to(device)
    x = torch.randn(4, 1, 28, 28).to(device)
    out = model(x)
    print(f"Pure SNN Output: {out.shape}")
    print(f"Input Channels: {model.backbone[0].in_channels} (Should be 1)")
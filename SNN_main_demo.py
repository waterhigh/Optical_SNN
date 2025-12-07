import torch
import torch.nn as nn
import torch.nn.functional as F
from spikingjelly.activation_based import neuron, functional, surrogate, layer
from OpticalVortexLayer import OpticalVortexLayer


class OECNN(nn.Module):
    """
    Optically-Enhanced Convolutional Spiking Neural Network
    每一步只用 1 个光学涡旋特征（1原图 + 1光学 = 2通道），干净、高效、物理最优
    """
    def __init__(self, num_classes=10, T=8):
        super(OECNN, self).__init__()
        self.T = T
        self.sim_size = 32

        # ====================== 1. 预处理 ======================
        self.preprocess = nn.Upsample(
            size=(self.sim_size, self.sim_size),
            mode='bilinear',
            align_corners=True
        )

        # ====================== 2. 光学涡旋层（物理核心） ======================
        self.optical = OpticalVortexLayer(System_size=self.sim_size)  # 32×32 完美适配

        # T 个时间步，使用 T 种不同的 (l,p) 模态（覆盖低通 → 边缘 → 纹理）
        self.configs = [
            (0, 0),   # T0: 高斯低通（保留整体亮度）
            (1, 0),   # T1: 经典涡旋边缘检测
            (-1, 0),  # T2: 反向涡旋（增强鲁棒性）
            (2, 0),   # T3: 更锐利边缘
            (3, 0),   # T4: 高频边缘提取
            (1, 1),   # T5: 纹理 + 角点
            (2, 1),   # T6: 高阶纹理
            (0, 1),   # T7: 径向纹理（p=1, l=0）
        ]

        # 可学习缩放系数：让网络自己决定“光学特征重要性”
        self.optical_scale = nn.Parameter(torch.tensor(1.0))

        # 每一步独立 BN（SNN 训练稳定关键！）
        self.step_bns = nn.ModuleList([
            nn.BatchNorm2d(2) for _ in range(self.T)
        ])

        # ====================== 3. SNN 骨干网络 ======================
        self.backbone = nn.Sequential(
            # 输入通道 = 2 (原图 + 当前步光学特征)
            layer.Conv2d(2, 64, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(64, affine=True),
            neuron.ParametricLIFNode(init_tau=4.0, surrogate_function=surrogate.ATan(), v_reset=0.0),

            layer.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(128, affine=True),
            neuron.ParametricLIFNode(init_tau=4.0, surrogate_function=surrogate.ATan(), v_reset=0.0),
            layer.MaxPool2d(2, 2),  # 16×16

            layer.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(256, affine=True),
            neuron.ParametricLIFNode(init_tau=4.0, surrogate_function=surrogate.ATan(), v_reset=0.0),

            layer.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(256, affine=True),
            neuron.ParametricLIFNode(init_tau=4.0, surrogate_function=surrogate.ATan(), v_reset=0.0),
            layer.MaxPool2d(2, 2),  # 8×8
        )

        # ====================== 4. 分类头 ======================
        self.fc = nn.Linear(256 * 8 * 8, 512)
        self.fc_lif = neuron.ParametricLIFNode(init_tau=4.0, surrogate_function=surrogate.ATan())
        self.dropout = nn.Dropout(p=0.4)
        self.classifier = nn.Linear(512, num_classes)

        # 初始化权重（对 SNN 很重要）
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
        # x: [B, 1, 28, 28] or [B, 1, 32, 32]
        x_raw = self.preprocess(x)  # → [B, 1, 32, 32]

        seq_inputs = []
        for t in range(self.T):
            l, p = self.configs[t % len(self.configs)]
            opt_feat = self.optical(x_raw, l=l, p=p)           # [B, 1, 32, 32]
            opt_feat = opt_feat * self.optical_scale.exp()     # 指数映射保证 >0

            # 拼接：原图 + 当前光学特征
            step_input = torch.cat([x_raw, opt_feat], dim=1)    # [B, 2, 32, 32]

            # 独立 BN
            step_input = self.step_bns[t](step_input)

            seq_inputs.append(step_input)

        x_seq = torch.stack(seq_inputs, dim=0)  # [T, B, 2, 32, 32]

        # SNN 前向
        out_spikes = functional.multi_step_forward(x_seq, self.backbone)  # [T, B, 256, 8, 8]

        # 分类
        out = out_spikes.flatten(2)           # [T, B, 256*8*8]
        out = self.fc(out)
        out = self.fc_lif(out)
        out = self.dropout(out)
        out = self.classifier(out)

        return out.mean(0)  # 时间平均输出

    # def reset(self):
    #     functional.reset_net(self)


# ============================= 测试代码 =============================
if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    model = OECNN(num_classes=10, T=8).to(device)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Optical w0 initial: {model.optical.w0.item():.3f}")
    print(f"Optical scale initial: {model.optical_scale.item():.3f}")

    x = torch.randn(4, 1, 28, 28).to(device)
    with torch.no_grad():
        out = model(x)
    print(f"Input: {x.shape} → Output: {out.shape}")
    print("OECNN (Physics-Correct + Training-Stable) 构建成功！")
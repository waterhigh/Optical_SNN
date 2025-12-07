# OpticalVortexLayer.py   ← 直接覆盖原来的文件
import torch
import torch.nn as nn
import torch.fft
import math   # 新增这行


class OpticalVortexLayer(nn.Module):
    def __init__(self, System_size=32):
        super(OpticalVortexLayer, self).__init__()
        self.N = System_size

        # 正确频域坐标（弧度/像素）
        fx = torch.fft.fftfreq(self.N, d=1.0)
        fy = torch.fft.fftfreq(self.N, d=1.0)
        u, v = torch.meshgrid(fx, fy, indexing='ij')
        u = u * 2 * torch.pi
        v = v * 2 * torch.pi

        self.register_buffer('rho_freq', torch.sqrt(u**2 + v**2))
        self.register_buffer('theta_freq', torch.atan2(v, u))

        # 推荐初始值 1.8（训练后会自动调节）
        self.w0 = nn.Parameter(torch.tensor(1.8))

    def get_laguerre_poly(self, p: int, l: int, x: torch.Tensor) -> torch.Tensor:
        alpha = abs(l)
        if p == 0:
            return torch.ones_like(x)
        elif p == 1:
            return alpha + 1 - x
        elif p == 2:
            return 0.5 * (x**2 - 2*(alpha + 2)*x + (alpha + 1)*(alpha + 2))
        elif p == 3:
            return (-x**3 + 3*(alpha + 3)*x**2 - 3*(alpha + 1)*(alpha + 2)*x +
                    (alpha + 1)*(alpha + 2)*(alpha + 3)) / 6.0
        else:
            return torch.ones_like(x)

    def forward(self, img, l=1, p=0):
            """
            img: [B, 1, N, N]
            """
            # 确保输入是 [B, 1, N, N]
            if img.dim() == 3:
                img = img.unsqueeze(1)
                
            assert img.shape[-2:] == (self.N, self.N)

            # 1. FFT
            img_fft = torch.fft.fft2(img.squeeze(1))
            img_fft = torch.fft.fftshift(img_fft)

            # 2. 归一化半径 (使用 math.sqrt)
            sqrt2 = math.sqrt(2.0)
            rho = sqrt2 * self.rho_freq / (self.w0 + 1e-8)

            L_term = self.get_laguerre_poly(p, l, rho**2)

            amplitude = (rho ** abs(l)) * torch.exp(-rho**2) * L_term
            phase = torch.exp(1j * l * self.theta_freq)
            lg_filter = amplitude * phase

            # 滤镜归一化
            max_amp = lg_filter.abs().max()
            if max_amp > 0:
                lg_filter = lg_filter / max_amp

            # 扩展维度匹配 batch [1, N, N] -> [1, N, N] (广播会自动处理 batch)
            lg_filter = lg_filter.unsqueeze(0).to(img_fft.dtype)

            # 3. 频域相乘 + IFFT
            filtered_fft = img_fft * lg_filter
            filtered_fft = torch.fft.ifftshift(filtered_fft)
            out_complex = torch.fft.ifft2(filtered_fft)

            # 4. 强度
            intensity = torch.abs(out_complex) # [B, N, N]

            # 5. [修正] 归一化到 [0,1]
            # 使用 keepdim=True 自动保持维度，避免 view 出错
            # max_val: [B, 1, 1]
            max_val = intensity.flatten(1).max(dim=1, keepdim=True)[0].unsqueeze(-1)
            intensity = intensity / (max_val + 1e-8)

            return intensity.unsqueeze(1).float()   # [B, 1, N, N]


if __name__ == '__main__':
    layer = OpticalVortexLayer(32).cuda()
    x = torch.randn(8, 1, 32, 32).cuda()
    for l, p in [(1,0), (-2,0), (3,1)]:
        out = layer(x, l=l, p=p)
        print(f"LG^{{{p}}}_{{{l}}} → {out.shape} range [{out.min():.3f}, {out.max():.3f}]")
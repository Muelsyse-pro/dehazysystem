import argparse
import torch
import numpy as np
import os
import yaml
import torchvision.transforms as T
from PIL import Image

# 添加当前目录到 Python 路径
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 直接引用原仓库的模块
from models.ddm import DenoisingDiffusion
from models.restoration import DiffusiveRestoration

# 打印当前工作目录
print(f"Current working directory: {os.getcwd()}")


def dict2namespace(config):
    namespace = argparse.Namespace()
    for key, value in config.items():
        if isinstance(value, dict):
            new_value = dict2namespace(value)
        else:
            new_value = value
        setattr(namespace, key, new_value)
    return namespace


def main():
    # 1. 读取配置文件
    print("🔧 读取配置: configs/allweather.yml")
    with open('configs/allweather.yml', 'r') as f:
        config = yaml.safe_load(f)
    config = dict2namespace(config)

    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    print(f"🚀 运行设备: {device}")
    config.device = device

    # 2. 初始化模型
    print("🧠 初始化模型...")
    
    # 创建 Args 类
    class Args:
        def __init__(self):
            self.resume = "checkpoints/final_weight.pth"
            self.grid_r = 16
            self.sampling_timesteps = 25
            self.test_set = "rainfog"
            self.image_folder = "results/images/"
            self.seed = 61

    args = Args()
    
    # 初始化扩散模型
    diffusion = DenoisingDiffusion(args, config)
    model = DiffusiveRestoration(diffusion, args, config)

    # 3. 加载权重
    ckpt_path = "checkpoints/final_weight.pth"
    print(f"📦 加载权重: {ckpt_path}")
    
    try:
        # 首先尝试使用原仓库的加载方法
        model.diffusion.load_ddm_ckpt(ckpt_path, ema=True)
        print("✅ 权重加载成功 (原仓库方法)")
    except Exception as e:
        print(f"⚠️ 原仓库加载方法失败: {e}")
        print("尝试手动加载权重...")
        
        loaded_state = torch.load(ckpt_path, map_location=device)
        
        # 自动识别 key
        if 'ema_helper' in loaded_state:
            state_dict = loaded_state['ema_helper']
            print("📦 从 ema_helper 加载权重")
        elif 'model' in loaded_state:
            state_dict = loaded_state['model']
            print("📦 从 model 加载权重")
        elif 'state_dict' in loaded_state:
            state_dict = loaded_state['state_dict']
            print("📦 从 state_dict 加载权重")
        else:
            state_dict = loaded_state
            print("📦 直接加载权重")
        
        # 去前缀
        if isinstance(state_dict, dict):
            state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}

        try:
            diffusion.model.load_state_dict(state_dict, strict=True)
            print("✅ 权重完美匹配 (Strict)")
        except Exception as e:
            print(f"⚠️ Strict加载失败，尝试宽松模式: {e}")
            diffusion.model.load_state_dict(state_dict, strict=False)
            print("✅ 权重已加载 (Relaxed)")

    # 4. 准备图片
    img_path = "test.jpg"
    if not os.path.exists(img_path):
        print("❌ 找不到 test.jpg")
        return

    img_pil = Image.open(img_path).convert("RGB")
    w, h = img_pil.size
    
    # 原仓库习惯：调整为 16 倍数
    # 使用更小的尺寸进行测试
    new_w = min((w // 16) * 16, 256)
    new_h = min((h // 16) * 16, 256)
    img_pil = img_pil.resize((new_w, new_h), Image.LANCZOS)
    print(f"🖼️ 处理尺寸: {new_w}x{new_h}")

    # 原仓库数据处理：[0, 1] -> [-1, 1]
    img_tensor = T.ToTensor()(img_pil).to(device)
    img_tensor = 2 * img_tensor - 1.0  # 转换到 [-1, 1] 范围
    img_tensor = img_tensor.unsqueeze(0)  # [1, 3, H, W]
    print(f"📊 输入张量形状: {img_tensor.shape}")

    # 5. 运行采样
    print("🚀 开始采样...")
    try:
        print(f"🔧 配置信息:")
        print(f"   - 数据条件: {config.data.conditional}")
        print(f"   - 图像大小: {config.data.image_size}")
        print(f"   - 模型通道: {config.model.in_channels}")
        print(f"   - 输出通道: {config.model.out_ch}")
        print(f"   - 模型隐藏通道: {config.model.ch}")
        
        with torch.no_grad():
            # 手动实现采样逻辑，添加详细日志
            print("📋 开始手动采样...")
            
            # 获取配置参数
            p_size = config.data.image_size
            print(f"🔧 补丁大小: {p_size}")
            
            # 创建重叠网格
            print("🔧 创建重叠网格...")
            h_list, w_list = model.overlapping_grid_indices(img_tensor, output_size=p_size, r=args.grid_r)
            corners = [(i, j) for i in h_list for j in w_list]
            print(f"🔧 网格角落数量: {len(corners)}")
            print(f"🔧 网格列表 - h: {h_list}, w: {w_list}")
            
            # 初始化噪声
            print("🔧 初始化噪声...")
            x = torch.randn(img_tensor.size(), device=diffusion.device)
            print(f"🔧 噪声形状: {x.shape}")
            
            # 调用采样方法
            print("🔧 调用 sample_image 方法...")
            output = diffusion.sample_image(img_tensor, x, patch_locs=corners, patch_size=p_size)
            print(f"✅ 采样完成，输出形状: {output.shape}")

        # 6. 后处理和保存
        print("🎨 后处理...")
        # 转换回 [0, 1] 范围
        output = (output + 1.0) / 2.0
        output = torch.clamp(output, 0.0, 1.0)
        
        # 保存结果
        save_path = "result.png"
        save_img = output.squeeze().cpu()
        print(f"🔧 保存图像...")
        T.ToPILImage()(save_img).save(save_path)
        print(f"✨ 成功！结果保存在: {save_path}")
        print(f"📁 结果文件路径: {os.path.abspath(save_path)}")
        
        # 检查文件是否存在
        if os.path.exists(save_path):
            print(f"✅ 文件已创建，大小: {os.path.getsize(save_path)} bytes")
        else:
            print(f"❌ 文件未创建")
            
    except Exception as e:
        print(f"❌ 采样过程失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

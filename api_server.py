import os
import io
import yaml
import argparse
import torch
import torchvision.transforms as T
from PIL import Image
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import Response, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

# 导入你的模型结构 (确保 models 文件夹在同级目录)
from models.ddm import DenoisingDiffusion
from models.restoration import DiffusiveRestoration


# ==========================================
# 1. 辅助配置类 (与 GUI 一致)
# ==========================================
class Args:
    def __init__(self):
        self.resume = "checkpoints/final_weight.pth"
        self.grid_r = 16
        self.sampling_timesteps = 25
        self.test_set = "rainfog"
        self.image_folder = "results/"
        self.seed = 61


def dict2namespace(config):
    namespace = argparse.Namespace()
    for key, value in config.items():
        if isinstance(value, dict):
            setattr(namespace, key, dict2namespace(value))
        else:
            setattr(namespace, key, value)
    return namespace


# ==========================================
# 2. 初始化 FastAPI 与全局模型
# ==========================================
app = FastAPI(
    title="图像去雾云端接口平台",
    description="""
    ## 欢迎来到 ProWeather 智能去雾算法开放平台！
    本接口基于先进的物理扩散模型 (Diffusion Model) 构建。

    👉 **开发者指引**：
    - **在线图形化测试**：请访问主页 [http://127.0.0.1:8000/](http://127.0.0.1:8000/) 
    - **接口调试工具**：点击下方 `/api/v1/dehaze` 接口右侧的 **[Try it out / 尝试一下]** 按钮即可发起请求。
    """,
    version="2.0.0",
    docs_url="/docs",
    redoc_url=None
)

# 允许跨域请求 (方便前端网页直接调用 API)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 全局变量存放模型
model_data = {}


@app.on_event("startup")
async def load_model_on_startup():
    """在服务器启动时，只加载一次模型权重到显存，避免每次请求都重复加载"""
    print("🚀 正在启动 AI 引擎，加载扩散模型权重...")
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    args = Args()

    config_path = 'configs/allweather.yml'
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = dict2namespace(yaml.safe_load(f))
            config.device = device

        diffusion = DenoisingDiffusion(args, config)
        model = DiffusiveRestoration(diffusion, args, config)

        ckpt = "checkpoints/final_weight.pth"
        if os.path.exists(ckpt):
            state = torch.load(ckpt, map_location=device)
            sd = state.get('model', state)
            if isinstance(sd, dict):
                sd = {k.replace('module.', ''): v for k, v in sd.items()}
            diffusion.model.load_state_dict(sd, strict=False)

            model_data['device'] = device
            model_data['diffusion'] = diffusion
            model_data['model'] = model
            model_data['config'] = config
            model_data['args'] = args
            print("✅ 模型加载完毕，API 准备就绪！请访问 http://127.0.0.1:8000/")
        else:
            print("⚠️ 找不到权重文件 checkpoints/final_weight.pth！")
    else:
        print("⚠️ 找不到配置文件 configs/allweather.yml！")


# ==========================================
# 3. 酷炫的中文 Web 指引页面 (主页)
# ==========================================
@app.get("/", response_class=HTMLResponse, summary="系统主页与操作指引", tags=["平台指引"])
async def root_page():
    html_content = """
    <!DOCTYPE html>
    <html lang="zh-CN">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>ProWeather 图像去雾开放平台</title>
        <style>
            body { font-family: 'Microsoft YaHei', sans-serif; background-color: #f4f7f6; color: #333; margin: 0; padding: 0; }
            .header { background-color: #0056b3; color: white; padding: 20px 0; text-align: center; box-shadow: 0 4px 6px rgba(0,0,0,0.1); }
            .container { max-width: 900px; margin: 30px auto; padding: 20px; background: white; border-radius: 10px; box-shadow: 0 4px 15px rgba(0,0,0,0.05); }
            h2 { color: #0056b3; border-bottom: 2px solid #e9ecef; padding-bottom: 10px; }
            .form-group { margin-bottom: 20px; }
            label { font-weight: bold; display: block; margin-bottom: 8px; }
            select, input[type="file"] { width: 100%; padding: 10px; border: 1px solid #ced4da; border-radius: 5px; font-size: 15px; }
            .btn { background-color: #28a745; color: white; border: none; padding: 12px 25px; font-size: 16px; border-radius: 5px; cursor: pointer; font-weight: bold; width: 100%; transition: 0.3s; }
            .btn:hover { background-color: #218838; }
            .btn:disabled { background-color: #6c757d; cursor: not-allowed; }
            .result-area { display: flex; gap: 20px; margin-top: 30px; }
            .img-box { flex: 1; text-align: center; border: 1px dashed #ccc; padding: 10px; border-radius: 5px; background: #fafafa; }
            .img-box img { max-width: 100%; border-radius: 5px; display: none; }
            .loader { display: none; text-align: center; margin-top: 20px; color: #0056b3; font-weight: bold; }
            .api-docs { margin-top: 40px; background: #e9ecef; padding: 15px; border-radius: 8px; }
            .api-docs a { color: #0056b3; text-decoration: none; font-weight: bold; }
        </style>
    </head>
    <body>
        <div class="header">
            <h1>🌥️ 基于扩散模型的图像去雾平台 - Web控制台</h1>
            <p>基于生成式扩散模型，一键还原清晰视界</p>
        </div>

        <div class="container">
            <h2>🚀 在线调用体验</h2>
            <form id="dehazeForm">
                <div class="form-group">
                    <label>1. 请选择有雾的图片 (JPG / PNG):</label>
                    <input type="file" id="imageInput" accept="image/*" required>
                </div>
                <div class="form-group">/
                    <label>2. 设定处理分辨率 (算法处理大小):</label>
                    <select id="targetSize">
                        <option value="256">极速预览模式 (256px)</option>
                        <option value="512" selected>均衡标准模式 (512px) - 推荐</option>
                        <option value="1024">高清精细模式 (1024px)</option>
                        <option value="0">原图满血模式 (最耗时)</option>
                    </select>
                </div>
                <div class="form-group">
                    <label>3. 设定采样步数 (物理去噪迭代次数):</label>
                    <select id="steps">
                        <option value="10">10 步 (快速生成，细节少)</option>
                        <option value="25" selected>25 步 (标准生成，效果佳)</option>
                        <option value="50">50 步 (极致生成，需等待)</option>
                    </select>
                </div>
                <button type="submit" class="btn" id="submitBtn">✨ 立即开始去雾分析</button>
            </form>

            <div class="loader" id="loader">
                ⏳ AI 模型正在燃烧显卡疯狂计算中，请耐心等待 (约需几秒至几十秒)...
            </div>

            <div class="result-area">
                <div class="img-box" id="origBox">
                    <p>📷 原图</p>
                    <img id="origImg" src="" alt="原图">
                </div>
                <div class="img-box" id="resBox">
                    <p>✨ 去雾结果</p>
                    <img id="resImg" src="" alt="结果图">
                </div>
            </div>

            <div class="api-docs">
                <h3>📖 开发者集成指南</h3>
                <p>本系统已开放标准的 RESTful API 接口，支持任何语言 (Python, Java, JS) 调用。</p>
                <p>👉 点击查看详细的 <b><a href="/docs" target="_blank">接口技术文档 (Swagger UI)</a></b></p>
            </div>
        </div>

        <script>
            document.getElementById('imageInput').addEventListener('change', function(e) {
                const file = e.target.files[0];
                if(file) {
                    const reader = new FileReader();
                    reader.onload = function(event) {
                        document.getElementById('origImg').src = event.target.result;
                        document.getElementById('origImg').style.display = 'block';
                    }
                    reader.readAsDataURL(file);
                }
            });

            document.getElementById('dehazeForm').addEventListener('submit', async function(e) {
                e.preventDefault();

                const fileInput = document.getElementById('imageInput');
                if(fileInput.files.length === 0) { alert('请先上传图片！'); return; }

                const formData = new FormData();
                formData.append('file', fileInput.files[0]);
                formData.append('target_size', document.getElementById('targetSize').value);
                formData.append('steps', document.getElementById('steps').value);

                const btn = document.getElementById('submitBtn');
                const loader = document.getElementById('loader');
                const resImg = document.getElementById('resImg');

                btn.disabled = true;
                btn.innerText = "处理中...";
                loader.style.display = "block";
                resImg.style.display = "none";

                try {
                    const response = await fetch('/api/v1/dehaze', {
                        method: 'POST',
                        body: formData
                    });

                    if(!response.ok) throw new Error('API 调用失败');

                    const blob = await response.blob();
                    const imageUrl = URL.createObjectURL(blob);

                    resImg.src = imageUrl;
                    resImg.style.display = 'block';
                } catch (error) {
                    alert('处理失败，请检查控制台或确保模型已正确加载！\\n' + error);
                } finally {
                    btn.disabled = false;
                    btn.innerText = "✨ 立即开始去雾分析";
                    loader.style.display = "none";
                }
            });
        </script>
    </body>
    </html>
    """
    return html_content


# ==========================================
# 4. 定义去雾核心 API 接口
# ==========================================
@app.post("/api/v1/dehaze", summary="核心算法：执行物理图像去雾", tags=["核心算法"])
async def dehaze_image(
        file: UploadFile = File(..., description="请上传需要处理的有雾图片 (支持 JPG/PNG)"),
        target_size: int = Form(512, description="处理分辨率：输入 256/512/1024。输入 0 代表以原图分辨率处理(最慢)"),
        steps: int = Form(25, description="扩散模型采样步数：输入 10/25/50。步数越高画面结构恢复越精细")
):
    """
    ### 接口说明
    接收前端传来的图片表单，利用底层的 **扩散模型 (Diffusion Model)** 进行物理级去雾推理。
    处理完成后，**不经过任何中间落地存储**，直接将去雾后的高质量 JPEG 图片以二进制流的形式返回给调用方。
    """
    if 'model' not in model_data:
        return {"error": "AI模型尚未就绪，请检查服务器后台报错。"}

    try:
        # 1. 读取前端上传的图片
        image_bytes = await file.read()
        orig_pil = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        w_orig, h_orig = orig_pil.size

        # 获取模型组件
        device = model_data['device']
        diffusion = model_data['diffusion']
        model = model_data['model']
        config = model_data['config']
        args = model_data['args']
        args.sampling_timesteps = steps

        # 2. 图像预处理 (缩放与 Padding 保护边缘机制，与 GUI 逻辑一致)
        pad_w, pad_h = 0, 0
        if target_size == 0:
            pad_w = (16 - w_orig % 16) % 16
            pad_h = (16 - h_orig % 16) % 16
            img_process = orig_pil
        else:
            scale = min(target_size / w_orig, target_size / h_orig, 1.0)
            new_w = int((w_orig * scale) // 16) * 16
            new_h = int((h_orig * scale) // 16) * 16
            new_w, new_h = max(new_w, 32), max(new_h, 32)
            img_process = orig_pil.resize((new_w, new_h), Image.LANCZOS)

        img_tensor = T.ToTensor()(img_process).to(device)
        img_tensor = 2 * img_tensor - 1.0
        img_tensor = img_tensor.unsqueeze(0)

        if target_size == 0 and (pad_w > 0 or pad_h > 0):
            import torch.nn.functional as F
            img_tensor = F.pad(img_tensor, (0, pad_w, 0, pad_h), mode='replicate')

        p_size = config.data.image_size
        h_list, w_list = model.overlapping_grid_indices(img_tensor, output_size=p_size, r=args.grid_r)
        corners = [(i, j) for i in h_list for j in w_list]

        # 3. 模型核心推理
        x = torch.randn(img_tensor.size(), device=device)
        with torch.no_grad():
            output = diffusion.sample_image(img_tensor, x, patch_locs=corners, patch_size=p_size)

        output = (output + 1.0) / 2.0
        output = torch.clamp(output, 0.0, 1.0)

        # 4. 后处理并还原真实尺寸
        if target_size == 0:
            if pad_w > 0 or pad_h > 0:
                output = output[:, :, :h_orig, :w_orig]
            result_final = T.ToPILImage()(output.squeeze().cpu())
        else:
            result_small = T.ToPILImage()(output.squeeze().cpu())
            result_final = result_small.resize((w_orig, h_orig), Image.LANCZOS)

        # 5. 将图片装载为内存字节流，直接打回前端
        img_byte_arr = io.BytesIO()
        result_final.save(img_byte_arr, format='JPEG', quality=95)
        img_byte_arr = img_byte_arr.getvalue()

        # 返回标准图片 Response，使浏览器/前端可以直接渲染
        return Response(content=img_byte_arr, media_type="image/jpeg")

    except Exception as e:
        return {"error": str(e)}


if __name__ == "__main__":
    # 在本地 8000 端口启动 API 微服务
    print("========================================")
    print("🌟 去雾服务正在启动...")
    print("访问指引页面: http://127.0.0.1:8000/")
    print("访问接口文档: http://127.0.0.1:8000/docs")
    print("========================================")
    uvicorn.run("api_server:app", host="0.0.0.0", port=8000, reload=False)
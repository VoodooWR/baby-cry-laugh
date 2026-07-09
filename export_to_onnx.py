import torch
import torch.nn as nn
from torchvision import models

def export_pytorch_to_onnx():
    # ==================== 1. 配置路径与参数 ====================
    model_path = "best_model_4class.pth"  # 训练好的 PyTorch 模型权重
    onnx_path = "best_model_4class.onnx"   # 导出的 ONNX 文件命名
    
    print(f"[1/4] 正在从 {model_path} 加载 PyTorch 模型...")
    
    # ==================== 2. 构建模型结构 ====================
    # 🛑 注意：这里必须与你训练时使用的网络一致，改用 resnet34
    model = models.resnet34() 
    
    # 最后一层输出修改为 4 分类
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, 4)
    
    # ==================== 3. 加载权重 ====================
    try:
        # 使用 cpu 模式加载，防止没有 GPU 报错
        checkpoint = torch.load(model_path, map_location=torch.device('cpu'))
        model.load_state_dict(checkpoint)
        print("  - 权重加载成功！")
    except Exception as e:
        print(f"❌ 权重加载失败，请检查文件是否存在或模型结构是否匹配。错误信息：\n{e}")
        return

    # 将模型设置为评估模式
    model.eval()

    # ==================== 4. 导出 ONNX ====================
    print("[2/4] 正在创建虚拟测试输入数据...")
    # 创建一个和我们输入图像大小一样 (1, 3, 224, 224) 的随机张量作为占位符
    dummy_input = torch.randn(1, 3, 224, 224)

    print(f"[3/4] 开始导出模型为 ONNX 格式到 {onnx_path}...")
    torch.onnx.export(
        model,                      # 要导出的 PyTorch 模型
        dummy_input,                # 虚拟输入数据
        onnx_path,                  # 导出的文件路径
        export_params=True,         # 导出训练好的参数权重
        opset_version=12,           # 推荐使用 opset 12 (板端 rknn 转换兼容性最好)
        do_constant_folding=True,   # 是否执行常量折叠优化
        input_names=['input'],      # 输入节点的名称（推理时用）
        output_names=['output'],    # 输出节点的名称
        dynamic_axes={              # 支持可变 Batch 维度（可不配，这里配上更为通用）
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )
    
    print(f"\n🎉 [4/4] 转换成功！ONNX 模型已保存在：\n👉 {onnx_path}")

if __name__ == '__main__':
    export_pytorch_to_onnx()
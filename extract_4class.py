import os
import shutil

# ==================== 1. 设置路径 ====================
# 获取当前脚本所在的文件夹路径 (即 C:/Users/29329/Desktop/facial_expression_project)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 原始数据的 train 和 test 路径
SRC_TRAIN = os.path.join(BASE_DIR, "RAF-DB", "DATASET", "train")
SRC_TEST = os.path.join(BASE_DIR, "RAF-DB", "DATASET", "test")

# 过滤后新数据集保存的路径
DST_DIR = os.path.join(BASE_DIR, "dataset_4class")

# ==================== 2. 确定我们要的 4 类表情文件夹 ====================
# 我们只提取 4, 5, 6, 7 这四个文件夹
MAPPING = {
    '4': '0_happy',    # 开心
    '5': '1_sadness',  # 悲伤
    '6': '2_angry',    # 愤怒
    '7': '3_neutral'   # 中性
}

# ==================== 3. 开始复制并过滤数据 ====================
print("🚀 开始为你提取 [开心、悲伤、愤怒、中性] 4种表情数据...")

# 循环处理训练集(train)和测试集(test)
for split_name, src_split_dir in [("train", SRC_TRAIN), ("test", SRC_TEST)]:
    # 我们把新文件夹里的测试集统一命名为 val（业界通用的验证集名字）
    dst_split_name = "train" if split_name == "train" else "val"
    
    # 检查原始文件夹在不在
    if not os.path.exists(src_split_dir):
        print(f"❌ 找不到原始文件夹：{src_split_dir}，请确认路径是否正确。")
        continue

    for old_num, new_name in MAPPING.items():
        src_folder = os.path.join(src_split_dir, old_num)
        dst_folder = os.path.join(DST_DIR, dst_split_name, new_name)
        
        if os.path.exists(src_folder):
            # 创建新的表情文件夹
            os.makedirs(dst_folder, exist_ok=True)
            
            # 读取里面所有的图片
            files = [f for f in os.listdir(src_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            
            # 复制过去
            for file_name in files:
                shutil.copy(
                    os.path.join(src_folder, file_name),
                    os.path.join(dst_folder, file_name)
                )
            print(f"  已成功提取 {split_name} 中的第 {old_num} 类 -> 新文件夹: {dst_split_name}/{new_name} ({len(files)}张)")

print(f"\n🎉 完美提取完成！")
print(f"👉 新的数据集保存在：{DST_DIR}")
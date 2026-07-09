import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

def main():
    # ==================== 1. 配置参数 ====================
    DATA_DIR = "./dataset_4class"  # 使用4分类文件夹
    BATCH_SIZE = 64
    NUM_EPOCHS = 35                 # 🛑 增加到 35 轮，给模型充足的时间收敛
    LEARNING_RATE = 0.0003          # 微调学习率
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ==================== 2. 数据增强与预处理 ====================
    data_transforms = {
        'train': transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ColorJitter(
                brightness=0.3,    
                contrast=0.3,      
                saturation=0.2,    
                hue=0.1            
            ),
            transforms.RandomHorizontalFlip(), 
            transforms.RandomRotation(15),     
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]) 
        ]),
        'val': transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    # ==================== 3. 加载数据集 ====================
    if not os.path.exists(DATA_DIR):
        print(f"❌ 找不到数据集目录 '{DATA_DIR}'！")
        return

    image_datasets = {
        'train': datasets.ImageFolder(os.path.join(DATA_DIR, 'train'), data_transforms['train']),
        'val': datasets.ImageFolder(os.path.join(DATA_DIR, 'val'), data_transforms['val'])
    }

    dataloaders = {
        x: DataLoader(image_datasets[x], batch_size=BATCH_SIZE, shuffle=(x == 'train'), num_workers=0)
        for x in ['train', 'val']
    }

    dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'val']}
    print(f"📢 数据载入成功！")
    print(f"   --- 训练集: {dataset_sizes['train']} 张， 验证集: {dataset_sizes['val']} 张")

    # ==================== 4. 构建更强大的 ResNet-34 网络 ====================
    # 🛑 升级到更为强大的 ResNet-34，能够提取更深层的表情特征
    print("🧠 正在加载 ResNet-34 预训练权重...")
    model = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)

    # 修改最后一层分类输出为 4
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, 4)
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    
    # 🛑 引入 weight_decay=1e-4（权重衰减）对抗过拟合，提高模型泛化能力
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    
    # 引入余弦退火学习率策略（Cosine Annealing），帮助模型更平滑地找到最优解
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)

    # ==================== 5. 开始训练 ====================
    best_acc = 0.0
    print(f"\n🚀 开始使用 ResNet-34 在设备【 {DEVICE} 】上训练，共 {NUM_EPOCHS} 轮...")

    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch {epoch+1}/{NUM_EPOCHS}")
        print("-" * 10)
        
        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
            else:
                model.eval()
                
            running_loss = 0.0
            running_corrects = 0
            
            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(DEVICE)
                labels = labels.to(DEVICE)
                
                optimizer.zero_grad()
                
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)
                    
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()
                        
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)
                
            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]
            
            if phase == 'train':
                scheduler.step()
                
            print(f"{phase.capitalize()} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")
            
            if phase == 'val' and epoch_acc > best_acc:
                best_acc = epoch_acc
                torch.save(model.state_dict(), "best_model_4class.pth")
                print(f"✨ 发现更好的模型！验证集准确率提升至: {best_acc:.4f}，参数已保存。")

    print(f"\n🎉 最终训练完成！最优验证集准确率: {best_acc:.4f}")

if __name__ == '__main__':
    main()
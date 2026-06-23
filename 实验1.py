import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体（用于绘图）
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def visualize_class_waves(X, y, samples_per_class=5, save_path='class_waves.png'):
    """
    展示每个类别的典型心跳波形
    X: 特征数组 (n_samples, 205)
    y: 标签数组 (n_samples,)
    samples_per_class: 每个类别随机展示的样本数
    save_path: 保存图片的路径
    """
    unique_labels = np.unique(y)
    n_classes = len(unique_labels)

    fig, axes = plt.subplots(1, n_classes, figsize=(15, 4), sharey=True)
    if n_classes == 1:
        axes = [axes]

    for ax, label in zip(axes, unique_labels):
        # 获取该类别的所有样本索引
        indices = np.where(y == label)[0]
        # 随机选择若干个样本（）
        selected = np.random.choice(indices, size=min(samples_per_class, len(indices)), replace=False)

        # 绘制每条样本的波形（透明度0.5，便于观察重叠部分）
        for idx in selected:
            ax.plot(X[idx], alpha=0.5, linewidth=0.8, color='gray')

        # 绘制该类别的平均波形（加粗突出）
        mean_wave = np.mean(X[indices], axis=0)
        ax.plot(mean_wave, color='red', linewidth=2, label='平均值')

        # 绘制标准差带
        std_wave = np.std(X[indices], axis=0)
        ax.fill_between(range(len(mean_wave)),
                        mean_wave - std_wave,
                        mean_wave + std_wave,
                        color='red', alpha=0.15, label='±1 std')

        ax.set_title(f'类别 {label} (n={len(indices)})')
        ax.set_xlabel('采样点')
        ax.set_ylabel('幅值')
        ax.legend()
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"各类别波形图已保存至: {save_path}")

def print_class_distribution(y, name="数据集"):
    """
    打印标签数组 y 中各个类别的数量及占比
    y: numpy 数组或列表，包含标签 0,1,2,3
    name: 打印时的前缀名称，如 '训练集'、'测试集'
    """
    unique, counts = np.unique(y, return_counts=True)
    total = len(y)
    print(f"\n=== {name} 类别分布 ===")
    for cls, cnt in zip(unique, counts):
        pct = cnt / total * 100
        print(f"类别 {cls}: {cnt} 个 ({pct:.1f}%)")
    print(f"总计: {total} 个样本\n")

# -------------------- 1. 数据读取 --------------------
def load_data(excel_path):
    df = pd.read_csv(excel_path)
    signals = []
    for s in df['heartbeat_signals']:
        vals = [float(x) for x in s.split(',')]
        signals.append(vals)
    X = np.array(signals, dtype=np.float32)
    y = df['label'].values.astype(np.int64)
    return X, y

X, y = load_data('data01/train.csv')

visualize_class_waves(X, y, samples_per_class=5, save_path='class_waves.png')

# 划分训练/测试
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print_class_distribution(y_train, name="训练集")
print_class_distribution(y_test, name="测试集")

# -------------------- 2. Dataset 定义 --------------------
class HeartbeatDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32).unsqueeze(1)
        self.y = torch.tensor(y, dtype=torch.long)
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

train_dataset = HeartbeatDataset(X_train, y_train)
test_dataset = HeartbeatDataset(X_test, y_test)
train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

# -------------------- 3. 模型定义 --------------------
class HeartbeatCNN(nn.Module):
    def __init__(self):
        super(HeartbeatCNN, self).__init__()
        self.conv1 = nn.Conv1d(1, 64, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(128, 256, kernel_size=5, padding=2)
        self.pool = nn.MaxPool1d(2)
        self.global_avg = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(256, 4)

    def forward(self, x):
        x = torch.relu(self.conv1(x)); x = self.pool(x)
        x = torch.relu(self.conv2(x)); x = self.pool(x)
        x = torch.relu(self.conv3(x)); x = self.pool(x)
        x = self.global_avg(x).view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc(x)
        return x

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = HeartbeatCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)

# -------------------- 4. 训练（并记录历史） --------------------
num_epochs = 50
train_losses, val_losses, val_abs_sums = [], [], []
best_val_loss = float('inf')
patience_counter = 0
early_stop_patience = 10

for epoch in range(num_epochs):
    # 训练
    model.train()
    train_loss = 0.0
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * inputs.size(0)
    train_loss /= len(train_loader.dataset)
    train_losses.append(train_loss)

    # 验证
    model.eval()
    val_loss = 0.0
    val_abs_sum = 0.0
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            val_loss += loss.item() * inputs.size(0)
            probs = torch.softmax(outputs, dim=1)
            one_hot = torch.eye(4, device=device)[labels]
            abs_sum = torch.sum(torch.abs(probs - one_hot), dim=1).sum().item()
            val_abs_sum += abs_sum
    val_loss /= len(test_loader.dataset)
    val_abs_sum /= len(test_loader.dataset)
    val_losses.append(val_loss)
    val_abs_sums.append(val_abs_sum)

    print(f"Epoch {epoch+1}: Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}, Val Abs-Sum={val_abs_sum:.4f}")

    scheduler.step(val_loss)
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        torch.save(model.state_dict(), 'best_model.pth')
    else:
        patience_counter += 1
        if patience_counter >= early_stop_patience:
            print("Early stopping.")
            break

# 加载最佳模型
model.load_state_dict(torch.load('best_model.pth'))
model.eval()

# -------------------- 5. 绘制训练曲线 --------------------
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(train_losses, label='Train Loss')
plt.plot(val_losses, label='Val Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.title('训练与验证损失曲线')

plt.subplot(1, 2, 2)
plt.plot(val_abs_sums, label='Val Abs-Sum', color='orange')
plt.xlabel('Epoch')
plt.ylabel('Abs-Sum')
plt.legend()
plt.title('验证集平均 Abs-Sum')
plt.tight_layout()
plt.savefig('training_curves.png', dpi=150)
plt.show()

# -------------------- 6. 测试集评估及混淆矩阵 --------------------
all_preds = []
all_labels = []
with torch.no_grad():
    for inputs, labels in test_loader:
        inputs = inputs.to(device)
        outputs = model(inputs)
        preds = torch.argmax(outputs, dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())

# 混淆矩阵
cm = confusion_matrix(all_labels, all_preds)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(cmap='Blues', values_format='d')

plt.title('测试集混淆矩阵')
plt.savefig('confusion_matrix.png', dpi=150)
plt.show()

# 计算整体准确率
acc = np.mean(np.array(all_preds) == np.array(all_labels))
print(f"测试集准确率: {acc:.4f}")

# 计算最终测试平均 Abs-Sum（重新计算确保一致）
total_abs_sum = 0.0
with torch.no_grad():
    for inputs, labels in test_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        probs = torch.softmax(outputs, dim=1)
        one_hot = torch.eye(4, device=device)[labels]
        abs_sum = torch.sum(torch.abs(probs - one_hot), dim=1).sum().item()
        total_abs_sum += abs_sum
final_abs_sum = total_abs_sum / len(test_loader.dataset)
print(f"最终测试集平均 Abs-Sum: {final_abs_sum:.4f}")

# -------------------- 7. 样本波形与预测概率可视化 --------------------
def plot_sample_with_prediction(idx, X_data, y_data, model, device):
    """绘制第 idx 个样本的波形及预测概率"""
    signal = X_data[idx]
    true_label = y_data[idx]
    input_tensor = torch.tensor(signal, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(input_tensor)
        prob = torch.softmax(output, dim=1).cpu().numpy().flatten()

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(signal, color='blue')
    plt.title(f'样本 {idx} 波形 (真实类别: {true_label})')
    plt.xlabel('采样点')
    plt.ylabel('幅值')

    plt.subplot(1, 2, 2)
    bars = plt.bar([0,1,2,3], prob, color=['#1f77b4','#ff7f0e','#2ca02c','#d62728'])
    plt.ylim(0, 1)
    plt.xticks([0,1,2,3], ['label_0','label_1','label_2','label_3'])
    plt.title('预测概率分布')
    # 显示具体数值
    for bar, p in zip(bars, prob):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, f'{p:.2f}', ha='center')
    plt.tight_layout()
    plt.savefig(f'sample_{idx}_pred.png', dpi=150)
    plt.show()

# 从测试集中随机选4个样本（确保每个类别至少选一个）
test_indices = np.random.choice(len(X_test), size=4, replace=False)
for idx in test_indices:
    plot_sample_with_prediction(idx, X_test, y_test, model, device)

# -------------------- 8. 生成提交文件 --------------------
all_dataset = HeartbeatDataset(X, y)
all_loader = DataLoader(all_dataset, batch_size=32, shuffle=False)
all_probs = []
with torch.no_grad():
    for inputs, _ in all_loader:
        inputs = inputs.to(device)
        outputs = model(inputs)
        probs = torch.softmax(outputs, dim=1).cpu().numpy()
        all_probs.append(probs)
all_probs = np.vstack(all_probs)

sub_df = pd.DataFrame({
    'id': np.arange(len(all_probs)),
    'label_0': all_probs[:, 0],
    'label_1': all_probs[:, 1],
    'label_2': all_probs[:, 2],
    'label_3': all_probs[:, 3]
})
sub_df.to_csv('submission.csv', index=False)
print("提交文件已生成: submission.csv")
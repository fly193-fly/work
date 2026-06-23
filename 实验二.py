import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, confusion_matrix, classification_report
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from collections import Counter
import os
import time
import warnings
warnings.filterwarnings('ignore')

# -------------------- 设置中文字体 --------------------
import matplotlib
import platform
if platform.system() == 'Windows':
    font_names = ['Microsoft YaHei', 'SimHei', 'SimSun']
else:
    font_names = ['WenQuanYi Zen Hei', 'Noto Sans CJK SC', 'Heiti SC', 'PingFang SC']
found_font = None
for fname in font_names:
    if fname in matplotlib.font_manager.get_font_names():
        found_font = fname
        break
if found_font is None:
    found_font = 'sans-serif'
    print("警告: 未找到中文字体，图表可能无法显示中文")
plt.rcParams['font.sans-serif'] = [found_font] + plt.rcParams['font.sans-serif']
plt.rcParams['axes.unicode_minus'] = False

# -------------------- 配置 --------------------
MAX_LEN = 500
BATCH_SIZE = 256
EMBED_DIM = 256
HIDDEN_SIZE = 256
NUM_LAYERS = 2
BIDIRECTIONAL = True
DROPOUT = 0.5
EPOCHS = 10
LR = 0.001
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

DATA_PATH = 'data/train_set.csv'
os.makedirs('figures', exist_ok=True)

CLASS_NAMES = ['科技', '股票', '体育', '娱乐', '时政', '社会', '教育',
               '财经', '家居', '游戏', '房产', '时尚', '彩票', '星座']
NUM_CLASSES = len(CLASS_NAMES)
CLASS_LABELS = list(range(NUM_CLASSES))

print(f"使用设备: {DEVICE}")
print("="*60)

# -------------------- 1. 数据加载 --------------------
def load_data(file_path):
    # 分隔符
    for sep in ['\t', ',']:
        try:
            df = pd.read_csv(file_path, sep=sep, header=0, encoding='utf-8-sig')
            if len(df.columns) >= 2:
                break
        except:
            continue
    else:
        df = pd.read_csv(file_path, sep=None, header=None, engine='python')
        if df.shape[1] >= 2:
            df.columns = ['label', 'text'] + [f'col{i}' for i in range(2, df.shape[1])]
        else:
            raise ValueError("无法解析数据文件")

    # 识别列名
    label_col, text_col = None, None
    for col in df.columns:
        if 'label' in col.lower() or '标签' in col:
            label_col = col
        if 'text' in col.lower() or '文本' in col or '内容' in col:
            text_col = col
    if label_col is None or text_col is None:
        label_col, text_col = df.columns[0], df.columns[1]
        df = df[[label_col, text_col]]
        df.columns = ['label', 'text']
    else:
        df = df[[label_col, text_col]]
        df.columns = ['label', 'text']

    # 清理
    df = df.dropna()
    df['label'] = df['label'].astype(int)
    # 仅保留有效标签 (0~13)
    df = df[df['label'].between(0, 13)]
    return df

print("正在加载数据...")
start_time = time.time()
df = load_data(DATA_PATH)
print(f"加载完成，共 {len(df)} 条样本，耗时 {time.time()-start_time:.2f}s")

y = df['label'].values
texts = df['text'].astype(str).values
class_counts = Counter(y)
print("各类别样本数:", dict(class_counts))

if len(class_counts) < NUM_CLASSES:
    missing = set(CLASS_LABELS) - set(class_counts.keys())
    print(f"警告: 缺失类别 {missing}，请检查数据完整性。")

# -------------------- 2. 文本转ID --------------------
print("正在将文本转为ID序列...")
def text_to_ids(text, max_len):
    parts = text.split()
    ids = [int(x) for x in parts if x.strip().isdigit()]
    if len(ids) > max_len:
        ids = ids[:max_len]
    else:
        ids = ids + [0] * (max_len - len(ids))
    return ids

# 使用列表推导
X = np.array([text_to_ids(t, MAX_LEN) for t in texts], dtype=np.int64)
print(f"数据矩阵形状: {X.shape}，内存占用: {X.nbytes / 1024**2:.2f} MB")
vocab_size = int(X.max()) + 1
print(f"词汇表大小: {vocab_size}")

del texts, df

# -------------------- 3. 划分数据集（分层抽样） --------------------
print("划分数据集 (8:2)...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"训练集: {len(X_train)} 条, 测试集: {len(X_test)} 条")
print("训练集类别分布:", Counter(y_train))

# -------------------- 4. 数据可视化 --------------------
# 4.1 训练集类别分布
plt.figure(figsize=(14, 7))
counter_train = Counter(y_train)
counts = [counter_train.get(i, 0) for i in CLASS_LABELS]
bars = plt.bar(CLASS_NAMES, counts, color=sns.color_palette("viridis", NUM_CLASSES))
plt.title('训练集各类别样本数量分布', fontsize=18, pad=20)
plt.xlabel('新闻类别', fontsize=15)
plt.ylabel('样本数量', fontsize=15)
plt.xticks(rotation=45, ha='right', fontsize=12)
plt.yticks(fontsize=12)
for bar, cnt in zip(bars, counts):
    if cnt > 0:
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 500,
                 f'{cnt:,}', ha='center', va='bottom', fontsize=11)
plt.tight_layout()
plt.savefig('figures/class_distribution.png', dpi=300, bbox_inches='tight')
plt.show()

# 4.2 文本长度分布（采样）
sample_texts = df_sample = pd.read_csv(DATA_PATH, sep='\t', nrows=10000)['text'].values
lengths = [len(t.split()) for t in sample_texts]
plt.figure(figsize=(12, 5))
plt.hist(lengths, bins=80, range=(0, 1200), color='skyblue', edgecolor='black', alpha=0.7)
plt.axvline(np.mean(lengths), color='red', linestyle='--', label=f'均值: {np.mean(lengths):.1f}')
plt.axvline(np.median(lengths), color='green', linestyle='-.', label=f'中位数: {np.median(lengths):.1f}')
plt.axvline(MAX_LEN, color='orange', linewidth=2, label=f'截断长度: {MAX_LEN}')
plt.title('文本长度分布 (采样10k条)', fontsize=16)
plt.xlabel('Token数量', fontsize=14)
plt.ylabel('频数', fontsize=14)
plt.legend(fontsize=12)
plt.tight_layout()
plt.savefig('figures/length_distribution.png', dpi=300, bbox_inches='tight')
plt.show()

# -------------------- 5. Dataset 和 DataLoader  --------------------
class NewsDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.long)
        self.y = torch.tensor(y, dtype=torch.long)
    def __len__(self):
        return len(self.y)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

train_dataset = NewsDataset(X_train, y_train)
test_dataset = NewsDataset(X_test, y_test)


train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=False)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=False)

del X, y, X_train, X_test, y_train, y_test

# -------------------- 6. 模型定义 --------------------
class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_size, num_layers, num_classes,
                 bidirectional=True, dropout=0.5):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_size, num_layers,
                            batch_first=True, bidirectional=bidirectional,
                            dropout=dropout if num_layers > 1 else 0)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * (2 if bidirectional else 1), num_classes)

    def forward(self, x):
        embedded = self.dropout(self.embedding(x))
        lstm_out, (h_n, _) = self.lstm(embedded)
        if self.lstm.bidirectional:
            hidden = torch.cat((h_n[-2], h_n[-1]), dim=1)
        else:
            hidden = h_n[-1]
        return self.fc(self.dropout(hidden))

model = LSTMClassifier(vocab_size, EMBED_DIM, HIDDEN_SIZE, NUM_LAYERS,
                       NUM_CLASSES, BIDIRECTIONAL, DROPOUT).to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.7)

print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")

# -------------------- 7. 训练与评估 --------------------
def train_epoch(loader, model, optimizer, criterion):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * X_batch.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == y_batch).sum().item()
        total += y_batch.size(0)
    return total_loss / total, correct / total

def eval_epoch(loader, model, criterion):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            total_loss += loss.item() * X_batch.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == y_batch).sum().item()
            total += y_batch.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y_batch.cpu().numpy())
    all_preds = [int(p) for p in all_preds]
    all_labels = [int(l) for l in all_labels]
    f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    return total_loss / total, correct / total, f1, all_preds, all_labels

# -------------------- 8. 训练循环 --------------------
print("\n开始训练...")
train_losses, train_accs = [], []
val_losses, val_accs, val_f1s = [], [], []
best_f1 = 0.0
best_state = None

start_time = time.time()
for epoch in range(1, EPOCHS + 1):
    epoch_start = time.time()
    train_loss, train_acc = train_epoch(train_loader, model, optimizer, criterion)
    val_loss, val_acc, val_f1, _, _ = eval_epoch(test_loader, model, criterion)
    scheduler.step()

    train_losses.append(train_loss)
    train_accs.append(train_acc)
    val_losses.append(val_loss)
    val_accs.append(val_acc)
    val_f1s.append(val_f1)

    if val_f1 > best_f1:
        best_f1 = val_f1
        best_state = model.state_dict().copy()

    epoch_time = time.time() - epoch_start
    print(f"Epoch {epoch:2d} | Time {epoch_time:.1f}s | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f} F1: {val_f1:.4f}")

total_time = time.time() - start_time
print(f"\n训练完成，总耗时 {total_time:.2f}s")
if best_state is not None:
    model.load_state_dict(best_state)
    print(f"加载最佳模型，验证F1 = {best_f1:.4f}")

# -------------------- 9. 训练曲线可视化 --------------------
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
axes[0,0].plot(range(1, EPOCHS+1), train_losses, 'o-', label='训练损失', linewidth=2)
axes[0,0].plot(range(1, EPOCHS+1), val_losses, 's-', label='验证损失', linewidth=2)
axes[0,0].set_title('损失函数收敛曲线', fontsize=16)
axes[0,0].set_xlabel('训练轮次', fontsize=14)
axes[0,0].set_ylabel('损失值', fontsize=14)
axes[0,0].legend(fontsize=12)
axes[0,0].grid(True)

axes[0,1].plot(range(1, EPOCHS+1), train_accs, 'o-', label='训练准确率', linewidth=2)
axes[0,1].plot(range(1, EPOCHS+1), val_accs, 's-', label='验证准确率', linewidth=2)
axes[0,1].set_title('准确率变化曲线', fontsize=16)
axes[0,1].set_xlabel('训练轮次', fontsize=14)
axes[0,1].set_ylabel('准确率', fontsize=14)
axes[0,1].legend(fontsize=12)
axes[0,1].grid(True)

axes[1,0].plot(range(1, EPOCHS+1), val_f1s, 'D-', color='purple', linewidth=2)
axes[1,0].set_title('验证集 Macro F1 曲线', fontsize=16)
axes[1,0].set_xlabel('训练轮次', fontsize=14)
axes[1,0].set_ylabel('Macro F1', fontsize=14)
axes[1,0].grid(True)
axes[1,0].set_ylim([0, 1])

axes[1,1].axis('off')
plt.tight_layout()
plt.savefig('figures/training_curves.png', dpi=300, bbox_inches='tight')
plt.show()

# -------------------- 10. 测试评估与可视化 --------------------
print("\n最终测试评估...")
test_loss, test_acc, test_f1, test_preds, test_labels = eval_epoch(test_loader, model, criterion)
print(f"测试集: Loss={test_loss:.4f}, Acc={test_acc:.4f}, Macro F1={test_f1:.4f}")

torch.save(model.state_dict(), 'news_classifier_best.pth')
print("模型已保存为 news_classifier_best.pth")

# 10.1 混淆矩阵
cm = confusion_matrix(test_labels, test_preds, labels=CLASS_LABELS)
plt.figure(figsize=(14, 12))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
            cbar_kws={'label': '样本数量'}, annot_kws={'size': 10})
plt.title('测试集混淆矩阵', fontsize=18)
plt.xlabel('预测类别', fontsize=15)
plt.ylabel('真实类别', fontsize=15)
plt.xticks(rotation=45, ha='right', fontsize=12)
plt.yticks(fontsize=12)
plt.tight_layout()
plt.savefig('figures/confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.show()

# 10.2 各类别 F1 分数
report = classification_report(test_labels, test_preds, target_names=CLASS_NAMES,
                               labels=CLASS_LABELS, output_dict=True, zero_division=0)
f1_per_class = [report[name]['f1-score'] for name in CLASS_NAMES]

plt.figure(figsize=(14, 7))
bars = plt.bar(CLASS_NAMES, f1_per_class, color=sns.color_palette("rocket", NUM_CLASSES))
plt.axhline(np.mean(f1_per_class), color='red', linestyle='--', linewidth=2,
            label=f'平均 F1 = {np.mean(f1_per_class):.3f}')
plt.title('各类别 F1 分数对比', fontsize=18)
plt.xlabel('新闻类别', fontsize=15)
plt.ylabel('F1 Score', fontsize=15)
plt.ylim([0, 1])
plt.xticks(rotation=45, ha='right', fontsize=12)
plt.yticks(fontsize=12)
for bar, score in zip(bars, f1_per_class):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
             f'{score:.3f}', ha='center', va='bottom', fontsize=11)
plt.legend(fontsize=12)
plt.tight_layout()
plt.savefig('figures/f1_per_class.png', dpi=300, bbox_inches='tight')
plt.show()

# 10.3 置信度分布（采样1000条）
model.eval()
all_probs, all_correct = [], []
sample_size = min(1000, len(test_dataset))
indices = np.random.choice(len(test_dataset), sample_size, replace=False)
sampled_data = torch.tensor([test_dataset[i][0].numpy() for i in indices], dtype=torch.long).to(DEVICE)
sampled_labels = torch.tensor([test_dataset[i][1] for i in indices], dtype=torch.long).to(DEVICE)

with torch.no_grad():
    outputs = model(sampled_data)
    probs = torch.softmax(outputs, dim=1)
    max_probs, preds = torch.max(probs, 1)
    all_probs = max_probs.cpu().numpy()
    all_correct = (preds.cpu() == sampled_labels.cpu()).numpy()

correct_probs = [p for p, c in zip(all_probs, all_correct) if c]
wrong_probs = [p for p, c in zip(all_probs, all_correct) if not c]

plt.figure(figsize=(10, 6))
plt.hist(correct_probs, bins=30, alpha=0.6, label='预测正确样本', color='green', edgecolor='black')
plt.hist(wrong_probs, bins=30, alpha=0.6, label='预测错误样本', color='red', edgecolor='black')
plt.title('模型预测概率置信度分布 (采样1000条)', fontsize=16)
plt.xlabel('Softmax 最大概率', fontsize=14)
plt.ylabel('样本频数', fontsize=14)
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('figures/confidence_distribution.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n所有可视化图片已保存至 ./figures/ 目录。")
print("实验报告所需图片列表:")
print("  - class_distribution.png       (数据说明：类别分布)")
print("  - length_distribution.png      (数据说明：文本长度)")
print("  - training_curves.png          (训练过程)")
print("  - confusion_matrix.png         (最终结果：混淆矩阵)")
print("  - f1_per_class.png             (最终结果：各类别F1)")
print("  - confidence_distribution.png  (附加：置信度分析)")
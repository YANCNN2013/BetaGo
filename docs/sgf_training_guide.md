# SGF数据集训练准备指南

本文档将指导您如何下载、解析和预处理SGF数据集，以便用于训练围棋NNUE模型。

## 1. 数据集选择

### 1.1 推荐数据集

**Leela Zero数据集** (推荐)
- 来源: https://leela.online-go.com/zero/
- 内容: 高质量的计算机对局数据
- 大小: 约6.5 GB (26个文件)
- 优点: 对局质量高，数量大，适合训练强AI

**使用工作流脚本选择数据集**:
```bash
python -m goai.utils.sgf_training_workflow
```

## 2. 数据集下载

### 2.1 使用工作流脚本下载

运行工作流脚本后，选择"1"下载Leela Zero数据集：

```
=== SGF数据集下载和训练准备工作流 ===
这个工作流将帮助您获取SGF数据集并准备用于训练

=== 可用的SGF数据集 ===

1. Leela Zero数据集 (推荐)
   - 位置: https://leela.online-go.com/zero/
   - 内容: 包含大量高质量计算机对局数据
   - 大小: 约6.5 GB (26个文件)
   - 文件: all_1M.sgf.xz 到 all_22M.sgf.xz
   - 优点: 对局质量高，数量大，适合训练强AI

...

请选择数据集 (1-3): 1
```

### 2.2 手动下载特定文件

如果您只想下载部分文件，可以使用以下代码：

```python
from goai.utils.download_leela_zero import LeelaZeroDownloader

# 创建下载器
downloader = LeelaZeroDownloader()

# 获取文件列表
file_list = downloader.get_file_list()

# 只下载特定文件（例如前5个）
for file_info in file_list[:5]:
    if file_info['filename'].endswith('.sgf.xz'):
        downloader.download_file(file_info)
```

## 3. 数据预处理

### 3.1 解压SGF文件

工作流脚本会自动使用Python内置模块解压压缩的SGF文件。如果您需要手动解压：

```python
# 手动解压xz文件
import lzma

with lzma.open('data/raw/leela_zero/all_1M.sgf.xz', 'rb') as f_in:
    with open('data/raw/leela_zero/all_1M.sgf', 'wb') as f_out:
        f_out.write(f_in.read())

# 手动解压zip文件
import zipfile

with zipfile.ZipFile('data/raw/leela_zero/best_v1.txt.zip', 'r') as zip_ref:
    zip_ref.extractall('data/raw/leela_zero/')
```

### 3.2 解析SGF文件

使用SGF解析器将SGF文件转换为程序可处理的格式：

```python
from goai.utils.sgf_parser import SGFParser

parser = SGFParser()

# 解析单个SGF文件
games = parser.parse_file('data/raw/leela_zero/all_1M.sgf')
print(f"解析出 {len(games)} 个对局")

# 查看第一个对局信息
if games:
    game = games[0]
    print(f"黑方: {game['black_player']}")
    print(f"白方: {game['white_player']}")
    print(f"结果: {game['result']}")
    print(f"对局步数: {len(game['moves'])}")
```

### 3.3 转换为训练数据格式

将SGF对局转换为NNUE训练所需的特征和标签：

```python
from goai.engine.cython.board import GoBoard
from goai.engine.nnue.network import NNUE

# 创建棋盘和网络实例
board = GoBoard(19)
network = NNUE()

# 转换单个对局
def convert_game_to_training_data(game):
    training_data = []
    board.reset()
    
    for move_idx, move in enumerate(game['moves']):
        player = 'black' if move_idx % 2 == 0 else 'white'
        
        # 获取当前棋盘状态的特征
        features = network.extract_features(board)
        
        # 计算当前局面的价值标签（可以使用胜负结果或搜索值）
        # 这里简单使用最终胜负作为标签
        label = 1.0 if game['result'].startswith('B') else -1.0
        
        # 保存训练样本
        training_data.append({
            'features': features,
            'label': label,
            'player': player,
            'move': move
        })
        
        # 下一手棋
        board.play_move(move['x'], move['y'])
    
    return training_data

# 转换所有对局
training_set = []
for game in games:
    training_set.extend(convert_game_to_training_data(game))
```

## 4. 数据增强

### 4.1 常见的数据增强技术

1. **棋盘旋转**：将棋盘旋转0°、90°、180°、270°
2. **棋盘翻转**：水平或垂直翻转棋盘
3. **颜色翻转**：交换黑白双方

```python
def augment_data(sample):
    augmented = []
    
    # 原始样本
    augmented.append(sample)
    
    # 旋转样本
    for rotation in [90, 180, 270]:
        rotated_features = rotate_board_features(sample['features'], rotation)
        augmented.append({
            'features': rotated_features,
            'label': sample['label'],
            'player': sample['player'],
            'move': rotate_move(sample['move'], rotation)
        })
    
    # 翻转样本
    flipped_features = flip_board_features(sample['features'])
    augmented.append({
        'features': flipped_features,
        'label': sample['label'],
        'player': sample['player'],
        'move': flip_move(sample['move'])
    })
    
    return augmented

# 应用数据增强
augmented_training_set = []
for sample in training_set[:100]:  # 只对部分样本进行增强
    augmented_training_set.extend(augment_data(sample))
```

## 5. 训练准备

### 5.1 数据分割

将数据集分为训练集、验证集和测试集：

```python
import numpy as np
from sklearn.model_selection import train_test_split

# 转换为numpy数组
features = np.array([sample['features'] for sample in training_set])
labels = np.array([sample['label'] for sample in training_set])

# 分割数据集
X_train, X_temp, y_train, y_temp = train_test_split(features, labels, test_size=0.2, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

print(f"训练集大小: {len(X_train)}")
print(f"验证集大小: {len(X_val)}")
print(f"测试集大小: {len(X_test)}")
```

### 5.2 保存训练数据

```python
# 保存为numpy格式
np.savez('data/processed/training_data.npz', 
         X_train=X_train, y_train=y_train,
         X_val=X_val, y_val=y_val,
         X_test=X_test, y_test=y_test)
```

## 6. 开始训练

### 6.1 使用NNUE训练脚本

```bash
python -m goai.engine.nnue.train --data_dir data/processed --model_dir models
```

### 6.2 训练参数设置

修改`goai/engine/nnue/train.py`中的训练参数：

```python
# 训练参数设置
learning_rate = 0.001
batch_size = 64
epochs = 10
dropout_rate = 0.2
validation_split = 0.1
```

## 7. 训练监控

### 7.1 查看训练进度

训练过程中，脚本会输出训练进度和损失值：

```
Epoch 1/10
1000/1000 [==============================] - 60s 60ms/step - loss: 0.6931 - val_loss: 0.6902
Epoch 2/10
1000/1000 [==============================] - 58s 58ms/step - loss: 0.6802 - val_loss: 0.6753
...
```

### 7.2 模型评估

训练完成后，可以使用测试集评估模型性能：

```python
from goai.engine.nnue.train import evaluate_model

# 加载模型和测试数据
model = load_model('models/nnue_model.h5')

test_loss, test_acc = evaluate_model(model, X_test, y_test)
print(f"测试损失: {test_loss:.4f}")
print(f"测试准确率: {test_acc:.4f}")
```

## 8. 最佳实践

1. **从少量数据开始**：先使用小部分数据测试训练流程
2. **数据质量优先**：使用高质量的对局数据，避免低质量数据
3. **合理设置训练参数**：根据硬件和数据量调整batch_size和学习率
4. **监控过拟合**：使用验证集监控模型性能，必要时使用早停
5. **定期保存模型**：训练过程中定期保存模型，避免意外中断

## 9. 高级话题

### 9.1 使用搜索值作为标签

使用MCTS搜索值作为训练标签，而不是简单的胜负结果：

```python
def get_search_value(board, move, network):
    # 使用MCTS获取当前局面的搜索值
    from goai.engine.mcts import MCTSNode
    
    mcts = MCTSNode(board.clone(), network)
    value = mcts.search(iterations=100)
    return value

# 转换为训练数据时使用搜索值作为标签
label = get_search_value(board, move, network)
```

### 9.2 多GPU训练

如果您有多个GPU，可以使用分布式训练：

```python
from tensorflow.keras.utils import multi_gpu_model

# 创建模型
with tf.device("/cpu:0"):
    model = NNUE()

# 使用多个GPU
gpu_model = multi_gpu_model(model, gpus=2)
gpu_model.compile(optimizer='adam', loss='mean_squared_error')

# 训练模型
gpu_model.fit(X_train, y_train, batch_size=128, epochs=10)
```

## 10. 故障排除

### 10.1 下载失败

- 检查网络连接
- 尝试使用代理
- 下载单个文件而不是全部文件

### 10.2 解析错误

- 检查SGF文件格式是否正确
- 确保文件已正确解压
- 尝试使用最新版本的SGF解析器

### 10.3 训练缓慢

- 减小batch_size
- 使用GPU进行训练
- 减少训练数据量

## 11. 资源链接

- [Leela Zero数据集](https://leela.online-go.com/zero/)
- [Go SGF格式规范](https://www.red-bean.com/sgf/)
- [围棋NNUE实现](https://github.com/glinscott/nnue-pytorch)

---

希望本指南能帮助您顺利完成SGF数据集的训练准备工作！如果您有任何问题，请随时提问。

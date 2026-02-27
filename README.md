# GoAI - 基于 NNUE 的围棋引擎

GoAI 是一个使用 Cython 实现的围棋 AI 引擎，集成了 NNUE（Efficiently Updatable Neural Network）神经网络和蒙特卡洛树搜索（MCTS）算法。

## 项目结构

```
GoAI/
├── data/                  # 训练数据目录
│   ├── raw/               # 原始训练数据
│   │   ├── leela_training/ # Leela 训练数据
│   │   └── leela_zero/     # Leela Zero 训练数据
├── docs/                  # 文档目录
    └── sgf_training_guide.md # SGF 训练指南
├── examples/              # 示例程序
│   └── simple_game.py     # 简单游戏示例
├── goai/                  # 主包
│   ├── engine/            # 引擎核心
│   │   ├── cython/        # Cython 高性能代码
│   │   │   ├── __init__.py
│   │   │   └── board.pyx  # 围棋棋盘实现
│   │   ├── nnue/          # NNUE 神经网络
│   │   │   ├── __init__.py
│   │   │   ├── network.pyx # 网络实现
│   │   │   └── train.py    # 网络训练代码
│   │   ├── __init__.py
│   │   └── mcts.py        # 蒙特卡洛树搜索
│   ├── utils/             # 工具函数
│   │   ├── __init__.py
│   │   ├── data_downloader.py # 数据下载工具
│   │   ├── sgf_parser.py  # SGF 文件解析器
│   │   └── ...            # 其他工具函数
│   └── __init__.py
├── tests/                 # 测试文件
│   ├── test_board.py      # 棋盘测试
│   ├── test_mcts.py       # MCTS 测试
│   ├── test_nnue.py       # NNUE 测试
│   └── ...                # 其他测试文件
├── .gitignore             # Git 忽略文件
├── nnue_model.npz         # 预训练模型
├── README.md              # 项目说明
└── setup.py               # 安装配置
```

## 依赖

- Python 3.7+
- Cython 0.29.0+
- NumPy 1.18.0+
- PyTorch 1.8.0+（可选，用于高级功能）
- Microsoft Visual C++ 14.0+（Windows）或 GCC（Linux/Mac）

## 安装

1. 安装依赖：

```bash
pip install cython numpy torch
```

2. 编译 Cython 扩展：

```bash
python setup.py build_ext --inplace
```

## 使用示例

### 简单游戏示例

```python
from goai.engine.mcts import GoEngine

# 创建围棋引擎（使用9x9棋盘）
engine = GoEngine(board_size=9, num_simulations=100)

print("初始棋盘状态:")
print(engine)

# 获取AI的最佳移动
ai_move = engine.get_ai_move()
print(f"AI下在：{ai_move}")

# 执行移动
engine.make_move(ai_move)

# 打印当前棋盘状态
print("当前棋盘状态:")
print(engine)
```

### 完整对战示例

运行示例程序：

```bash
python examples/simple_game.py
```

### 神经网络训练示例

#### 基本训练命令

```bash
# 使用默认参数训练（自动搜索data目录下的SGF文件）
python -m goai.engine.nnue.train

# 使用指定SGF文件训练
python -m goai.engine.nnue.train --sgf_files data/raw/leela_zero/all_1M.sgf data/raw/leela_zero/all_2M.sgf

# 自定义训练参数
python -m goai.engine.nnue.train --board_size 19 --num_games 1000 --epochs 20 --batch_size 64 --learning_rate 0.001
```

#### 训练参数说明

- `--sgf_files`: 指定SGF文件路径（可选，默认搜索data目录）
- `--board_size`: 棋盘大小（默认9）
- `--num_games`: 处理的对局数量（默认100）
- `--epochs`: 训练轮数（默认10）
- `--batch_size`: 批次大小（默认32）
- `--learning_rate`: 学习率（默认0.01）
- `--output_model`: 输出模型路径（默认nnue_model.npz）

#### 训练流程

1. 数据准备：确保data目录下有SGF格式的围棋对局数据
2. 开始训练：运行上述命令启动训练
3. 监控进度：训练过程中会显示损失值和进度
4. 模型保存：训练完成后模型会保存到指定路径

#### 自定义训练数据生成

```python
from goai.engine.nnue.train import DataGenerator
from goai.engine.nnue.network import NNUE
from goai.engine.nnue.train import NNUETrainer

# 创建数据生成器
data_generator = DataGenerator(board_size=9)

# 从SGF文件生成训练数据
training_data = data_generator.generate_training_data_from_sgf(num_games=500)

# 创建NNUE网络
input_size = 9 * 9 * 4  # 每个位置4个特征
nnue = NNUE(input_size=input_size, hidden_size=256, output_size=1)

# 创建训练器
trainer = NNUETrainer(nnue, learning_rate=0.01, batch_size=32)

# 开始训练
trainer.train(training_data, epochs=10)

# 保存模型
nnue.save('custom_model.npz')
```

## 核心功能

### 1. 围棋规则实现
- 支持标准围棋规则
- 提子、劫争、双活等特殊情况处理
- 支持19x19、13x13、9x9等不同大小的棋盘

### 2. NNUE 神经网络
- 高效的可更新神经网络
- 棋盘特征提取
- 位置评估函数
- 增量更新支持
- 支持从SGF文件生成训练数据
- 支持自定义模型大小和训练参数
- 模型保存与加载功能

### 3. 蒙特卡洛树搜索
- UCT（Upper Confidence Bound for Trees）算法
- 节点选择、扩展、模拟、回溯
- 并行搜索支持

### 4. 数据处理与训练
- 支持SGF文件解析
- 自动搜索训练数据目录
- 批量训练与增量学习
- 训练进度监控
- 支持不同棋盘大小的训练数据生成

## 测试

运行测试套件：

```bash
python -m unittest discover tests
```

## 开发

### 代码风格
- 使用 Cython 编写高性能部分
- 遵循 PEP 8 代码风格
- 提供完整的文档注释

### 性能优化
- 使用 Cython 静态类型
- 禁用边界检查和环绕检查
- 使用 NumPy 数组进行高效计算

## 许可证

本项目采用 MIT 许可证。

## 贡献

欢迎提交 Issue 和 Pull Request！

## 参考资料

- [NNUE: Efficiently Updatable Neural Network](https://arxiv.org/abs/1902.01370)
- [Monte Carlo Tree Search](https://en.wikipedia.org/wiki/Monte_Carlo_tree_search)
- [Go Rules](https://www.wikihow.com/Play-Go)
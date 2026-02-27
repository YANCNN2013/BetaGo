# GoAI - 基于 NNUE 的围棋引擎

GoAI 是一个使用 Cython 实现的围棋 AI 引擎，集成了 NNUE（Efficiently Updatable Neural Network）神经网络和蒙特卡洛树搜索（MCTS）算法。

## 项目结构

```
GoAI/
├── goai/                  # 主包
│   ├── engine/            # 引擎核心
│   │   ├── cython/        # Cython 高性能代码
│   │   │   ├── __init__.py
│   │   │   └── board.pyx  # 围棋棋盘实现
│   │   ├── nnue/          # NNUE 神经网络
│   │   │   ├── __init__.py
│   │   │   └── network.pyx # 网络实现
│   │   ├── __init__.py
│   │   └── mcts.py        # 蒙特卡洛树搜索
│   ├── utils/             # 工具函数
│   │   └── __init__.py
│   └── __init__.py
├── tests/                 # 测试文件
│   ├── test_board.py      # 棋盘测试
│   ├── test_nnue.py       # NNUE 测试
│   └── test_mcts.py       # MCTS 测试
├── examples/              # 示例程序
│   └── simple_game.py     # 简单游戏示例
├── setup.py               # 安装配置
└── README.md              # 项目说明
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

### 3. 蒙特卡洛树搜索
- UCT（Upper Confidence Bound for Trees）算法
- 节点选择、扩展、模拟、回溯
- 并行搜索支持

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
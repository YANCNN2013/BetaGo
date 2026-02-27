import numpy as np
import random
import argparse
import time
import os
from goai.engine.cython.board import GoBoard
from goai.engine.nnue.network import NNUE
from goai.utils.sgf_parser import SGFParser

# 棋子状态常量（与Cython内部枚举保持一致）
EMPTY = 0
BLACK = 1
WHITE = 2

class DataGenerator:
    """数据生成器类"""
    
    def __init__(self, sgf_files=None, board_size=19):
        """初始化数据生成器"""
        self.sgf_files = sgf_files or []
        self.board_size = board_size
        self.parser = SGFParser()
    
    def generate_training_data_from_sgf(self, num_games=100):
        """从SGF文件生成训练数据"""
        training_data = []
        games_processed = 0
        
        for sgf_file in self.sgf_files:
            try:
                games = self.parser.parse_file(sgf_file)
                print(f"从 {sgf_file} 解析出 {len(games)} 个对局")
                
                for game in games[:min(len(games), num_games - games_processed)]:
                    # 转换为训练数据
                    board = GoBoard(self.board_size)
                    moves = game['moves']
                    result = game['result']
                    
                    # 计算目标值
                    target = 1.0 if result.startswith('B') else -1.0
                    
                    # 生成多个训练样本（每10步生成一个样本）
                    for i in range(0, len(moves), 10):
                        # 复制棋盘到当前步数
                        board_copy = GoBoard(self.board_size)
                        for move in moves[:i]:
                            if isinstance(move, tuple) and len(move) == 3:
                                # 格式为 (player, x, y)
                                player, x, y = move
                                if board_copy.is_valid_move(x, y):
                                    board_copy.make_move(x, y)
                            elif isinstance(move, dict) and 'x' in move and 'y' in move:
                                # 旧格式兼容
                                if board_copy.is_valid_move(move['x'], move['y']):
                                    board_copy.make_move(move['x'], move['y'])
                        
                        training_data.append((board_copy, target))
                    
                    games_processed += 1
                    if games_processed >= num_games:
                        return training_data
                        
            except Exception as e:
                print(f"处理 {sgf_file} 失败: {e}")
        
        return training_data
    
    def generate_training_data_random(self, num_samples=1000):
        """生成随机训练数据（作为后备）"""
        training_data = []
        
        for _ in range(num_samples):
            # 创建随机棋盘状态
            board = GoBoard(self.board_size)
            
            # 随机下10-30步棋
            num_moves = random.randint(10, 30)
            for __ in range(num_moves):
                legal_moves = []
                for x in range(board.size):
                    for y in range(board.size):
                        if board.is_valid_move(x, y):
                            legal_moves.append((x, y))
                
                if not legal_moves:
                    break
                
                # 随机选择一个合法移动
                move = random.choice(legal_moves)
                board.make_move(move[0], move[1])
            
            # 生成模拟目标值
            black_stones = np.sum(board.board == BLACK)
            white_stones = np.sum(board.board == WHITE)
            target = (black_stones - white_stones) / (black_stones + white_stones)
            
            # 确保目标值在 [-1, 1] 范围内
            target = max(-1.0, min(1.0, target))
            
            training_data.append((board, target))
        
        return training_data

class NNUETrainer:
    """NNUE 网络训练器"""
    
    def __init__(self, nnue, learning_rate=0.01, batch_size=32):
        """初始化训练器"""
        self.nnue = nnue
        self.learning_rate = learning_rate
        self.batch_size = batch_size
    
    def generate_training_data(self, num_samples=1000):
        """生成模拟训练数据（实际应用中应该使用真实对局数据）"""
        training_data = []
        
        for _ in range(num_samples):
            # 创建随机棋盘状态
            board = GoBoard(size=9)
            
            # 随机下10-30步棋
            num_moves = random.randint(10, 30)
            for __ in range(num_moves):
                legal_moves = []
                for x in range(board.size):
                    for y in range(board.size):
                        if board.is_valid_move(x, y):
                            legal_moves.append((x, y))
                
                if not legal_moves:
                    break
                
                # 随机选择一个合法移动
                move = random.choice(legal_moves)
                board.make_move(move[0], move[1])
            
            # 生成模拟目标值（实际应用中应该使用真实胜负结果）
            # 这里我们简单地将黑方的子数减去白方的子数作为目标值
            black_stones = np.sum(board.board == BLACK)
            white_stones = np.sum(board.board == WHITE)
            target = (black_stones - white_stones) / (black_stones + white_stones)
            
            # 确保目标值在 [-1, 1] 范围内
            target = max(-1.0, min(1.0, target))
            
            training_data.append((board, target))
        
        return training_data
    
    def train(self, training_data, epochs=10):
        """训练NNUE网络"""
        num_samples = len(training_data)
        
        for epoch in range(epochs):
            total_loss = 0.0
            
            # 打乱训练数据
            random.shuffle(training_data)
            
            # 批量训练
            for i in range(0, num_samples, self.batch_size):
                batch = training_data[i:i+self.batch_size]
                
                for board, target in batch:
                    # 提取特征并前向传播
                    self.nnue.extract_features(board.board, board.current_player)
                    self.nnue.forward()
                    
                    # 计算损失
                    prediction = self.nnue.output_activations[0]
                    loss = (target - prediction) ** 2
                    total_loss += loss
                    
                    # 反向传播更新权重
                    self.nnue.update(self.learning_rate, target)
            
            # 打印训练进度
            average_loss = total_loss / num_samples
            print(f"Epoch {epoch+1}/{epochs}, Loss: {average_loss:.6f}")

def main():
    """主函数"""
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='训练NNUE网络使用SGF数据')
    parser.add_argument('--sgf_files', type=str, nargs='+', help='SGF文件路径列表')
    parser.add_argument('--board_size', type=int, default=9, help='棋盘大小')
    parser.add_argument('--num_games', type=int, default=100, help='要处理的对局数量')
    parser.add_argument('--epochs', type=int, default=10, help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=32, help='批次大小')
    parser.add_argument('--learning_rate', type=float, default=0.01, help='学习率')
    parser.add_argument('--output_model', type=str, default='nnue_model.npz', help='输出模型路径')
    
    args = parser.parse_args()
    
    # 如果没有提供SGF文件，搜索data目录下的SGF文件
    if not args.sgf_files:
        print("未提供SGF文件，正在搜索data目录...")
        import glob
        sgf_files = glob.glob(os.path.join('data', '**', '*.sgf'), recursive=True)
        if not sgf_files:
            print("错误：未找到任何SGF文件！")
            return
        print(f"找到 {len(sgf_files)} 个SGF文件")
    else:
        sgf_files = args.sgf_files
    
    # 创建NNUE网络
    input_size = args.board_size * args.board_size * 4  # 每个位置4个特征
    nnue = NNUE(input_size=input_size, hidden_size=256, output_size=1)
    
    # 创建数据生成器
    data_generator = DataGenerator(sgf_files=sgf_files, board_size=args.board_size)
    
    # 从SGF文件生成训练数据
    print("从SGF文件生成训练数据...")
    training_data = data_generator.generate_training_data_from_sgf(num_games=args.num_games)
    if not training_data:
        print("错误：未能生成训练数据！")
        return
    print(f"生成了 {len(training_data)} 个训练样本")
    
    # 创建训练器并开始训练
    trainer = NNUETrainer(nnue, learning_rate=args.learning_rate, batch_size=args.batch_size)
    print("开始训练...")
    trainer.train(training_data, epochs=args.epochs)
    
    # 保存训练好的模型
    nnue.save(args.output_model)
    print(f"模型已保存到 {args.output_model}")

if __name__ == "__main__":
    main()
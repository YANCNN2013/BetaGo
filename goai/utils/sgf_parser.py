import os
import re
from goai.engine.cython.board import GoBoard

# 棋子状态常量（与Cython内部枚举保持一致）
EMPTY = 0
BLACK = 1
WHITE = 2

class SGFParser:
    """SGF 文件解析器"""
    
    def __init__(self, board_size=19):
        """初始化解析器"""
        self.board_size = board_size
    
    def parse_sgf_file(self, file_path):
        """解析单个SGF文件"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # 提取游戏信息
            game_info = self._extract_game_info(content)
            
            # 提取落子序列
            moves = self._extract_moves(content)
            
            return game_info, moves
        except Exception as e:
            print(f"解析 SGF 文件 {file_path} 失败: {e}")
            return None, None
    
    def parse_file(self, file_path):
        """解析单个SGF文件（别名，兼容旧接口）"""
        game_info, moves = self.parse_sgf_file(file_path)
        if game_info and moves:
            # 转换为DataGenerator期望的格式
            game_data = {
                'moves': [(player, x, y) for player, x, y in moves],
                'result': game_info['result']
            }
            return [game_data]
        return []
    
    def _extract_game_info(self, content):
        """提取游戏信息"""
        info = {}
        
        # 提取玩家信息
        black_match = re.search(r'PB\[([^\]]+)\]', content)
        white_match = re.search(r'PW\[([^\]]+)\]', content)
        result_match = re.search(r'RE\[([^\]]+)\]', content)
        date_match = re.search(r'DT\[([^\]]+)\]', content)
        
        info['black_player'] = black_match.group(1) if black_match else "Unknown"
        info['white_player'] = white_match.group(1) if white_match else "Unknown"
        info['result'] = result_match.group(1) if result_match else "Unknown"
        info['date'] = date_match.group(1) if date_match else "Unknown"
        
        return info
    
    def _extract_moves(self, content):
        """提取落子序列"""
        moves = []
        
        # 匹配所有B[xx]和W[xx]模式
        move_matches = re.finditer(r'(B|W)\[([^\]]+)\]', content)
        
        for match in move_matches:
            player = match.group(1)
            move_str = match.group(2)
            
            if move_str and len(move_str) >= 2:
                # 转换SGF坐标为内部坐标
                x, y = self._sgf_to_internal(move_str)
                moves.append((player, x, y))
        
        return moves
    
    def _sgf_to_internal(self, sgf_coord):
        """将SGF坐标转换为内部坐标"""
        # SGF坐标格式：(a-i, a-i)对应(19x19棋盘的1-19列, 1-19行)
        # 内部坐标格式：(0-18, 0-18)对应(1-19行, 1-19列)
        
        col = ord(sgf_coord[0]) - ord('a')
        row = self.board_size - 1 - (ord(sgf_coord[1]) - ord('a'))
        
        return row, col
    
    def generate_training_data(self, sgf_files, output_dir):
        """生成训练数据"""
        print(f"正在生成训练数据，共 {len(sgf_files)} 个文件...")
        
        os.makedirs(output_dir, exist_ok=True)
        
        total_positions = 0
        for file_idx, file_path in enumerate(sgf_files):
            game_info, moves = self.parse_sgf_file(file_path)
            
            if not moves:
                continue
            
            # 创建棋盘
            board = GoBoard(size=self.board_size)
            
            # 模拟落子，生成训练数据
            for move_idx, (player, x, y) in enumerate(moves):
                if player == 'B':
                    current_player = Stone.BLACK
                else:
                    current_player = Stone.WHITE
                
                # 检查移动是否合法
                if not board.is_valid_move(x, y):
                    continue
                
                # 保存当前棋盘状态作为训练数据
                position_data = {
                    'board': board.board.copy(),
                    'current_player': current_player,
                    'move': (x, y),
                    'game_info': game_info
                }
                
                # 保存为numpy文件
                np_file = os.path.join(output_dir, f"pos_{file_idx}_{move_idx}.npz")
                import numpy as np
                np.savez(np_file, **position_data)
                
                total_positions += 1
                
                # 执行落子
                board.make_move(x, y)
            
            # 处理游戏结果
            result = game_info['result']
            if 'B+' in result:
                final_winner = BLACK
            elif 'W+' in result:
                final_winner = WHITE
            else:
                final_winner = EMPTY  # 和棋
            
            print(f"处理文件 {file_path} 完成，生成 {len(moves)} 个训练位置")
        
        print(f"训练数据生成完成！共生成 {total_positions} 个训练位置")
        return total_positions
    
    def batch_parse_sgf_dir(self, input_dir, output_dir):
        """批量解析目录中的所有SGF文件"""
        print(f"正在批量解析 SGF 目录: {input_dir}")
        
        # 收集所有SGF文件
        sgf_files = []
        for root, _, files in os.walk(input_dir):
            for file in files:
                if file.lower().endswith('.sgf'):
                    sgf_files.append(os.path.join(root, file))
        
        print(f"共找到 {len(sgf_files)} 个 SGF 文件")
        
        # 生成训练数据
        return self.generate_training_data(sgf_files, output_dir)

if __name__ == "__main__":
    parser = SGFParser(board_size=19)
    
    # 示例：解析单个文件
    # game_info, moves = parser.parse_sgf_file("data/raw/go4go_sample/game_1.sgf")
    # print(f"游戏信息: {game_info}")
    # print(f"落子序列长度: {len(moves)}")
    
    # 示例：批量解析目录
    # parser.batch_parse_sgf_dir("data/raw/go4go_sample", "data/processed/training_data")
import os
import random
from datetime import datetime

class SGFGenerator:
    """模拟SGF文件生成器"""
    
    def __init__(self, board_size=19):
        """初始化生成器"""
        self.board_size = board_size
    
    def _random_move(self):
        """生成随机落子坐标"""
        x = random.randint(0, self.board_size - 1)
        y = random.randint(0, self.board_size - 1)
        return x, y
    
    def _internal_to_sgf(self, x, y):
        """将内部坐标转换为SGF坐标"""
        # 内部坐标：(0-18, 0-18)对应(1-19行, 1-19列)
        # SGF坐标：(a-i, a-i)对应(1-19列, 1-19行)
        
        sgf_col = chr(ord('a') + y)
        sgf_row = chr(ord('a') + (self.board_size - 1 - x))
        return sgf_col + sgf_row
    
    def generate_sgf(self, num_moves=100, black_win=True):
        """生成单个SGF文件内容"""
        sgf_content = """
(;GM[1]FF[4]CA[UTF-8]AP[GoAI]ST[2]
RU[Japanese]
SZ[19]
KM[6.5]
HA[0]
DT[{date}]
PB[BlackPlayer]
PW[WhitePlayer]
RE[{result}]
""".format(
            date=datetime.now().strftime("%Y-%m-%d"),
            result="B+R" if black_win else "W+R"
        )
        
        # 生成随机落子序列
        for move_num in range(num_moves):
            player = "B" if move_num % 2 == 0 else "W"
            x, y = self._random_move()
            sgf_move = self._internal_to_sgf(x, y)
            sgf_content += "{player}[{move}]\n".format(player=player, move=sgf_move)
        
        sgf_content += ")"
        
        return sgf_content
    
    def generate_samples(self, num_samples=100, output_dir="data/raw/sgf_samples"):
        """生成多个SGF样本文件"""
        print(f"正在生成 {num_samples} 个SGF样本文件...")
        
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        for i in range(num_samples):
            # 随机决定黑方是否获胜
            black_win = random.choice([True, False])
            
            # 随机决定对局长度（50-150步）
            num_moves = random.randint(50, 150)
            
            # 生成SGF内容
            sgf_content = self.generate_sgf(num_moves=num_moves, black_win=black_win)
            
            # 保存到文件
            filename = os.path.join(output_dir, f"game_{i+1}.sgf")
            with open(filename, 'w', encoding='utf-8') as f:
                f.write(sgf_content)
            
            if (i + 1) % 10 == 0:
                print(f"已生成 {i + 1} 个SGF文件")
        
        print(f"SGF样本文件生成完成！保存到 {output_dir}")
        return num_samples

def main():
    """主函数"""
    # 创建生成器
    generator = SGFGenerator(board_size=19)
    
    # 生成100个SGF样本文件
    generator.generate_samples(num_samples=100, output_dir="data/raw/sgf_samples")

if __name__ == "__main__":
    main()
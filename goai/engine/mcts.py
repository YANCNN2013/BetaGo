import numpy as np
import random
from collections import defaultdict

from goai.engine.cython.board import GoBoard, Stone
from goai.engine.nnue.network import NNUE

class MCTSNode:
    """蒙特卡洛树搜索节点"""
    
    def __init__(self, board, parent=None, move=None):
        """初始化节点"""
        self.board = board  # 当前棋盘状态
        self.parent = parent  # 父节点
        self.move = move  # 从父节点到当前节点的移动
        self.children = []  # 子节点列表
        self.visits = 0  # 访问次数
        self.wins = 0  # 获胜次数
        self.untried_moves = self._get_legal_moves()  # 未尝试的合法移动
        self.nnue = None  # NNUE 评估器
    
    def _get_legal_moves(self):
        """获取所有合法移动"""
        legal_moves = []
        size = self.board.size
        
        for x in range(size):
            for y in range(size):
                if self.board.is_valid_move(x, y):
                    legal_moves.append((x, y))
        
        # 添加弃权选项
        legal_moves.append("pass")
        
        return legal_moves
    
    def select(self, c_param=1.4):
        """选择子节点（UCT算法）"""
        return max(self.children, key=lambda node: node.wins / node.visits + \
                   c_param * np.sqrt(2 * np.log(self.visits) / node.visits))
    
    def expand(self):
        """扩展节点"""
        move = self.untried_moves.pop(random.randint(0, len(self.untried_moves) - 1))
        
        # 创建新棋盘状态
        new_board = GoBoard(self.board.size)
        new_board.board = np.copy(self.board.board)
        new_board.current_player = self.board.current_player
        new_board.ko[0] = self.board.ko[0]
        new_board.ko[1] = self.board.ko[1]
        new_board.black_captured = self.board.black_captured
        new_board.white_captured = self.board.white_captured
        new_board.move_count = self.board.move_count
        
        # 执行移动
        if move == "pass":
            new_board.pass_move()
        else:
            new_board.make_move(move[0], move[1])
        
        # 创建子节点
        child_node = MCTSNode(new_board, self, move)
        self.children.append(child_node)
        
        return child_node
    
    def simulate(self):
        """模拟游戏（快速落子直到结束）"""
        simulate_board = GoBoard(self.board.size)
        simulate_board.board = np.copy(self.board.board)
        simulate_board.current_player = self.board.current_player
        simulate_board.ko[0] = self.board.ko[0]
        simulate_board.ko[1] = self.board.ko[1]
        simulate_board.black_captured = self.board.black_captured
        simulate_board.white_captured = self.board.white_captured
        simulate_board.move_count = self.board.move_count
        
        # 最多模拟 200 步
        for _ in range(200):
            legal_moves = []
            size = simulate_board.size
            
            # 获取所有合法移动
            for x in range(size):
                for y in range(size):
                    if simulate_board.is_valid_move(x, y):
                        legal_moves.append((x, y))
            
            if not legal_moves:
                # 没有合法移动，弃权
                simulate_board.pass_move()
            else:
                # 随机选择一个合法移动
                move = random.choice(legal_moves)
                simulate_board.make_move(move[0], move[1])
        
        # 使用 NNUE 评估最终状态
        if self.nnue is not None:
            return self.nnue.evaluate(simulate_board.board, simulate_board.current_player)
        
        # 如果没有 NNUE，返回随机值
        return random.uniform(-1, 1)
    
    def backpropagate(self, result):
        """回溯更新节点统计信息"""
        self.visits += 1
        self.wins += result
        
        if self.parent:
            # 结果对父节点来说是相反的
            self.parent.backpropagate(-result)
    
    def is_fully_expanded(self):
        """检查节点是否完全扩展"""
        return len(self.untried_moves) == 0

class MCTS:
    """蒙特卡洛树搜索类"""
    
    def __init__(self, nnue=None):
        """初始化 MCTS"""
        self.nnue = nnue
    
    def search(self, initial_board, num_simulations=1000, c_param=1.4):
        """执行蒙特卡洛树搜索"""
        root = MCTSNode(initial_board)
        root.nnue = self.nnue
        
        for _ in range(num_simulations):
            node = root
            
            # 选择阶段
            while node.is_fully_expanded() and node.children:
                node = node.select(c_param)
            
            # 扩展阶段
            if not node.is_fully_expanded():
                node = node.expand()
                node.nnue = self.nnue
            
            # 模拟阶段
            result = node.simulate()
            
            # 回溯阶段
            node.backpropagate(result)
        
        # 返回访问次数最多的子节点对应的移动
        best_child = max(root.children, key=lambda node: node.visits)
        return best_child.move

class GoEngine:
    """围棋引擎类"""
    
    def __init__(self, board_size=19, num_simulations=1000):
        """初始化围棋引擎"""
        self.board = GoBoard(board_size)
        self.nnue = NNUE()
        self.mcts = MCTS(self.nnue)
        self.num_simulations = num_simulations
    
    def make_move(self, move):
        """执行移动"""
        if move == "pass":
            return self.board.pass_move()
        else:
            # 将坐标转换为内部表示
            # 假设输入格式为 "A1"，需要转换为 (18, 0) 等
            x, y = self._move_to_coords(move)
            return self.board.make_move(x, y)
    
    def get_ai_move(self):
        """获取AI的最佳移动"""
        move = self.mcts.search(self.board, self.num_simulations)
        
        if move == "pass":
            return "pass"
        else:
            return self._coords_to_move(move[0], move[1])
    
    def _move_to_coords(self, move):
        """将移动字符串转换为坐标"""
        if len(move) < 2:
            raise ValueError(f"无效的移动格式: {move}")
        
        # 处理列（字母）
        col_char = move[0].upper()
        col = ord(col_char) - ord('A')
        
        # 处理行（数字）
        row_str = move[1:]
        row = self.board.size - int(row_str)
        
        return row, col
    
    def _coords_to_move(self, x, y):
        """将坐标转换为移动字符串"""
        col = chr(ord('A') + y)
        row = self.board.size - x
        return f"{col}{row}"
    
    def reset(self):
        """重置棋盘"""
        self.board = GoBoard(self.board.size)
    
    def __str__(self):
        """字符串表示"""
        return str(self.board)
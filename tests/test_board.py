import unittest
import numpy as np
from goai.engine.cython.board import GoBoard, Stone

class TestGoBoard(unittest.TestCase):
    """测试围棋棋盘功能"""
    
    def setUp(self):
        """设置测试环境"""
        self.board = GoBoard(size=9)  # 使用9x9棋盘进行测试
    
    def test_initialization(self):
        """测试棋盘初始化"""
        self.assertEqual(self.board.size, 9)
        self.assertEqual(self.board.current_player, Stone.BLACK)
        self.assertEqual(np.sum(self.board.board), 0)  # 棋盘应为空
    
    def test_valid_move(self):
        """测试合法移动"""
        # 中心位置应该是合法的
        self.assertTrue(self.board.is_valid_move(4, 4))
        
        # 棋盘外的位置应该是非法的
        self.assertFalse(self.board.is_valid_move(-1, 0))
        self.assertFalse(self.board.is_valid_move(9, 9))
    
    def test_make_move(self):
        """测试落子功能"""
        # 执行一次合法移动
        result = self.board.make_move(4, 4)
        self.assertTrue(result)
        self.assertEqual(self.board.get_stone(4, 4), Stone.BLACK)
        self.assertEqual(self.board.current_player, Stone.WHITE)
    
    def test_capture(self):
        """测试提子功能"""
        # 构建一个可以被提子的场景
        # X: 黑棋, O: 白棋, .: 空
        # . . . . . . . . .
        # . . . . . . . . .
        # . . X X X . . . .
        # . . X O X . . . .
        # . . X X X . . . .
        # . . . . . . . . .
        # . . . . . . . . .
        # . . . . . . . . .
        # . . . . . . . . .
        
        # 放置黑棋
        self.board.make_move(2, 2)  # X
        self.board.make_move(2, 3)  # X
        self.board.make_move(2, 4)  # X
        self.board.make_move(3, 2)  # X
        self.board.make_move(3, 4)  # X
        self.board.make_move(4, 2)  # X
        self.board.make_move(4, 3)  # X
        self.board.make_move(4, 4)  # X
        
        # 此时应该轮到白棋，放置在中间位置
        self.assertEqual(self.board.current_player, Stone.WHITE)
        self.board.make_move(3, 3)  # O
        
        # 现在再次轮到黑棋，在白棋旁边落子，应该可以提掉白棋
        self.assertEqual(self.board.current_player, Stone.BLACK)
        self.board.make_move(1, 3)  # X
        self.board.make_move(5, 3)  # X
        self.board.make_move(3, 1)  # X
        self.board.make_move(3, 5)  # X
        
        # 现在白棋应该被提掉
        self.assertEqual(self.board.get_stone(3, 3), Stone.EMPTY)
        self.assertEqual(self.board.black_captured, 1)
    
    def test_ko(self):
        """测试劫争规则"""
        # 构建一个劫争场景
        
        # 放置黑棋
        self.board.make_move(4, 4)  # X
        self.board.make_move(4, 5)  # O
        self.board.make_move(5, 4)  # X
        self.board.make_move(3, 5)  # O
        self.board.make_move(3, 4)  # X
        self.board.make_move(4, 3)  # O
        
        # 形成劫争
        self.board.make_move(5, 5)  # X
        self.board.make_move(4, 4)  # O (提掉中间的黑棋)
        
        # 此时黑棋不能立即提回（劫争规则）
        self.assertFalse(self.board.is_valid_move(4, 4))

if __name__ == '__main__':
    unittest.main()
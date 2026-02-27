import unittest
import numpy as np
from goai.engine.cython.board import GoBoard, Stone
from goai.engine.nnue.network import NNUE

class TestNNUE(unittest.TestCase):
    """测试 NNUE 神经网络功能"""
    
    def setUp(self):
        """设置测试环境"""
        self.nnue = NNUE()
        self.board = GoBoard(size=9)
    
    def test_initialization(self):
        """测试 NNUE 初始化"""
        self.assertEqual(self.nnue.input_size, 9 * 9 * 4)  # 9x9棋盘，4个特征
        self.assertEqual(self.nnue.hidden_size, 256)
        self.assertEqual(self.nnue.output_size, 1)
    
    def test_extract_features(self):
        """测试特征提取功能"""
        # 在中心位置放置一个黑棋
        self.board.make_move(4, 4)
        
        # 提取特征
        self.nnue.extract_features(self.board.board, self.board.current_player)
        
        # 检查中心位置的特征
        center_idx = (4 * 9 + 4) * 4
        
        # 中心位置应该是黑棋（特征1）
        self.assertEqual(self.nnue.input_activations[center_idx], 1.0)
        
        # 其他特征应该为0
        self.assertEqual(self.nnue.input_activations[center_idx + 1], 0.0)  # 白棋
        self.assertEqual(self.nnue.input_activations[center_idx + 2], 0.0)  # 空且黑方
        self.assertEqual(self.nnue.input_activations[center_idx + 3], 1.0)  # 空且白方（当前玩家）
    
    def test_forward(self):
        """测试前向传播"""
        # 提取特征
        self.nnue.extract_features(self.board.board, self.board.current_player)
        
        # 执行前向传播
        self.nnue.forward()
        
        # 检查输出值在合理范围内
        output = self.nnue.output_activations[0]
        self.assertGreaterEqual(output, -1.0)
        self.assertLessEqual(output, 1.0)
    
    def test_evaluate(self):
        """测试评估功能"""
        # 评估空棋盘
        score = self.nnue.evaluate(self.board.board, self.board.current_player)
        
        # 检查评分在合理范围内
        self.assertGreaterEqual(score, -1.0)
        self.assertLessEqual(score, 1.0)

if __name__ == '__main__':
    unittest.main()
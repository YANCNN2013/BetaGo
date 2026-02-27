import unittest
from goai.engine.cython.board import GoBoard
from goai.engine.mcts import MCTSNode, MCTS
from goai.engine.nnue.network import NNUE

class TestMCTS(unittest.TestCase):
    """测试 MCTS 搜索功能"""
    
    def setUp(self):
        """设置测试环境"""
        self.board = GoBoard(size=5)  # 使用5x5棋盘进行测试
        self.nnue = NNUE()
        self.mcts = MCTS(self.nnue)
    
    def test_node_initialization(self):
        """测试 MCTS 节点初始化"""
        node = MCTSNode(self.board)
        
        # 检查节点初始化
        self.assertEqual(node.board.size, 5)
        self.assertIsNone(node.parent)
        self.assertIsNone(node.move)
        self.assertEqual(len(node.children), 0)
        self.assertEqual(node.visits, 0)
        self.assertEqual(node.wins, 0)
    
    def test_get_legal_moves(self):
        """测试获取合法移动"""
        node = MCTSNode(self.board)
        legal_moves = node.untried_moves
        
        # 空棋盘应该有很多合法移动（5x5=25个位置 + 1个弃权）
        self.assertGreater(len(legal_moves), 0)
        self.assertIn("pass", legal_moves)
    
    def test_expand(self):
        """测试节点扩展"""
        node = MCTSNode(self.board)
        initial_untried = len(node.untried_moves)
        
        # 扩展一个节点
        child = node.expand()
        
        # 检查扩展后的状态
        self.assertEqual(len(node.children), 1)
        self.assertEqual(len(node.untried_moves), initial_untried - 1)
        self.assertIs(child.parent, node)
    
    def test_simulation(self):
        """测试模拟功能"""
        node = MCTSNode(self.board)
        node.nnue = self.nnue
        
        # 执行一次模拟
        result = node.simulate()
        
        # 检查结果在合理范围内
        self.assertGreaterEqual(result, -1.0)
        self.assertLessEqual(result, 1.0)

if __name__ == '__main__':
    unittest.main()
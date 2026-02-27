from goai.engine.cython.board import GoBoard
from goai.engine.mcts import GoEngine

def main():
    """简单的围棋游戏示例"""
    print("=== 围棋 AI 引擎示例 ===")
    print()
    
    # 创建围棋引擎（使用9x9棋盘）
    engine = GoEngine(board_size=9, num_simulations=100)
    
    print("初始棋盘状态:")
    print(engine)
    print()
    
    # 简单的游戏示例：人类vsAI
    print("开始游戏！黑棋先下（人类），白棋后下（AI）")
    print()
    
    game_over = False
    pass_count = 0
    
    while not game_over:
        if engine.board.current_player == 1:  # 黑棋（人类）
            print("轮到你下（黑棋）")
            print("请输入落子位置（如：D5），或输入 'pass' 弃权：")
            
            while True:
                move = input().strip()
                
                if move.lower() == "quit":
                    print("游戏结束")
                    return
                
                try:
                    if engine.make_move(move):
                        if move.lower() == "pass":
                            pass_count += 1
                        else:
                            pass_count = 0
                        break
                    else:
                        print("非法移动，请重新输入：")
                except Exception as e:
                    print(f"错误：{e}，请重新输入：")
        else:  # 白棋（AI）
            print("AI正在思考...")
            ai_move = engine.get_ai_move()
            print(f"AI下在：{ai_move}")
            
            if ai_move == "pass":
                pass_count += 1
            else:
                pass_count = 0
            
            engine.make_move(ai_move)
        
        # 打印当前棋盘状态
        print()
        print("当前棋盘状态:")
        print(engine)
        print()
        
        # 检查游戏是否结束（连续两次弃权）
        if pass_count >= 2:
            print("游戏结束！")
            print(f"黑方提子：{engine.board.black_captured}")
            print(f"白方提子：{engine.board.white_captured}")
            game_over = True

if __name__ == "__main__":
    main()
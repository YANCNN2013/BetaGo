# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True

import numpy as np
cimport numpy as np
from libc.stdint cimport uint8_t, uint16_t, int8_t

# 棋子状态常量
cdef enum Stone:
    EMPTY = 0
    BLACK = 1
    WHITE = 2

# 方向常量（上下左右）
cdef int DIRECTIONS[4][2]
DIRECTIONS[0][0] = -1; DIRECTIONS[0][1] = 0  # 上
DIRECTIONS[1][0] = 1; DIRECTIONS[1][1] = 0   # 下
DIRECTIONS[2][0] = 0; DIRECTIONS[2][1] = -1  # 左
DIRECTIONS[3][0] = 0; DIRECTIONS[3][1] = 1   # 右

cdef class GoBoard:
    """围棋棋盘类"""
    
    cdef public int size
    cdef public uint8_t[:, :] board
    cdef public uint8_t current_player
    cdef public uint8_t ko[2]  # 劫争位置
    cdef public int black_captured
    cdef public int white_captured
    cdef public int move_count
    
    def __init__(self, int size=19):
        """初始化棋盘"""
        self.size = size
        self.board = np.zeros((size, size), dtype=np.uint8)
        self.current_player = BLACK
        self.ko[0] = self.size
        self.ko[1] = self.size
        self.black_captured = 0
        self.white_captured = 0
        self.move_count = 0
    
    cpdef int get_stone(self, int x, int y):
        """获取指定位置的棋子"""
        if 0 <= x < self.size and 0 <= y < self.size:
            return self.board[x, y]
        return EMPTY
    
    cpdef bint is_valid_move(self, int x, int y):
        """检查落子是否有效"""
        cdef int i, nx, ny
        cdef uint8_t stone
        cdef bint can_capture = False
        
        # 检查位置是否在棋盘内
        if x < 0 or x >= self.size or y < 0 or y >= self.size:
            return False
        
        # 检查位置是否为空
        if self.board[x, y] != EMPTY:
            return False
        
        # 检查是否是劫争位置
        if x == self.ko[0] and y == self.ko[1]:
            return False
        
        # 检查是否有气或者能提子
        self.board[x, y] = self.current_player
        
        # 检查是否自杀
        if self._count_liberties(x, y) == 0:
            # 检查是否能提对方的子
            can_capture = False
            for i in range(4):
                nx = x + DIRECTIONS[i][0]
                ny = y + DIRECTIONS[i][1]
                if 0 <= nx < self.size and 0 <= ny < self.size:
                    stone = self.board[nx, ny]
                    if stone != EMPTY and stone != self.current_player:
                        if self._count_liberties(nx, ny) == 0:
                            can_capture = True
                            break
            
            self.board[x, y] = EMPTY
            return can_capture
        
        self.board[x, y] = EMPTY
        return True
    
    cpdef bint make_move(self, int x, int y):
        """落子并执行相关操作"""
        cdef int i, nx, ny, captures, count, j, nnx, nny
        cdef uint8_t opponent, prev_ko_x, prev_ko_y
        
        if not self.is_valid_move(x, y):
            return False
        
        opponent = self._get_opponent()
        
        # 保存之前的劫争位置
        prev_ko_x = self.ko[0]
        prev_ko_y = self.ko[1]
        
        # 落子
        self.board[x, y] = self.current_player
        self.move_count += 1
        
        # 初始化新的劫争位置
        self.ko[0] = self.size
        self.ko[1] = self.size
        
        # 提掉对方没有气的子
        captures = 0
        for i in range(4):
            nx = x + DIRECTIONS[i][0]
            ny = y + DIRECTIONS[i][1]
            if 0 <= nx < self.size and 0 <= ny < self.size:
                if self.board[nx, ny] == opponent:
                    captures += self._capture_group(nx, ny)
        
        # 检查是否形成新的劫争
        if captures == 1:
            # 检查是否是单点提子
            for i in range(4):
                nx = x + DIRECTIONS[i][0]
                ny = y + DIRECTIONS[i][1]
                if 0 <= nx < self.size and 0 <= ny < self.size:
                    if self.board[nx, ny] == EMPTY:
                        # 检查这个位置周围是否只有当前玩家的棋子
                        count = 0
                        for j in range(4):
                            nnx = nx + DIRECTIONS[j][0]
                            nny = ny + DIRECTIONS[j][1]
                            if 0 <= nnx < self.size and 0 <= nny < self.size:
                                if self.board[nnx, nny] == self.current_player:
                                    count += 1
                        if count == 3:
                            self.ko[0] = nx
                            self.ko[1] = ny
                            break
        
        # 交换玩家
        self.current_player = opponent
        return True
    
    cpdef bint pass_move(self):
        """弃权"""
        self.current_player = self._get_opponent()
        self.ko[0] = self.size
        self.ko[1] = self.size
        self.move_count += 1
        return True
    
    cdef int _count_liberties(self, int x, int y):
        """计算一个棋子所在棋串的气"""
        cdef uint8_t[:, :] visited = np.zeros((self.size, self.size), dtype=np.uint8)
        cdef int stack[361][2]  # 最大19x19棋盘，所以栈的大小设置为361
        cdef int top = 0
        cdef int i, nx, ny, count = 0
        cdef uint8_t stone = self.board[x, y]
        
        stack[top][0] = x
        stack[top][1] = y
        top += 1
        visited[x, y] = 1
        
        while top > 0:
            top -= 1
            x = stack[top][0]
            y = stack[top][1]
            
            for i in range(4):
                nx = x + DIRECTIONS[i][0]
                ny = y + DIRECTIONS[i][1]
                
                if 0 <= nx < self.size and 0 <= ny < self.size:
                    if self.board[nx, ny] == EMPTY:
                        count += 1
                    elif self.board[nx, ny] == stone and not visited[nx, ny]:
                        visited[nx, ny] = 1
                        stack[top][0] = nx
                        stack[top][1] = ny
                        top += 1
        
        return count
    
    cdef int _capture_group(self, int x, int y):
        """提掉一个棋串"""
        cdef int stack[361][2]  # 最大19x19棋盘，所以栈的大小设置为361
        cdef int top = 0
        cdef int i, nx, ny, count = 0
        cdef uint8_t stone = self.board[x, y]
        
        stack[top][0] = x
        stack[top][1] = y
        top += 1
        self.board[x][y] = EMPTY
        count += 1
        
        while top > 0:
            top -= 1
            x = stack[top][0]
            y = stack[top][1]
            
            for i in range(4):
                nx = x + DIRECTIONS[i][0]
                ny = y + DIRECTIONS[i][1]
                
                if 0 <= nx < self.size and 0 <= ny < self.size:
                    if self.board[nx][ny] == stone:
                        self.board[nx][ny] = EMPTY
                        count += 1
                        stack[top][0] = nx
                        stack[top][1] = ny
                        top += 1
        
        # 更新提子数
        if stone == BLACK:
            self.white_captured += count
        else:
            self.black_captured += count
        
        return count
    
    cdef uint8_t _get_opponent(self):
        """获取对手"""
        if self.current_player == BLACK:
            return WHITE
        return BLACK
    
    def __str__(self):
        """字符串表示"""
        cdef int x, y
        result = "  "
        
        # 列标签
        for y in range(self.size):
            result += chr(ord('A') + y) + " "
        result += "\n"
        
        # 棋盘内容
        for x in range(self.size):
            result += f"{self.size - x:2d}"  # 行标签
            for y in range(self.size):
                if self.board[x][y] == BLACK:
                    result += "● "
                elif self.board[x][y] == WHITE:
                    result += "○ "
                else:
                    result += ". "
            result += f"{self.size - x}\n"
        
        # 列标签
        result += "  "
        for y in range(self.size):
            result += chr(ord('A') + y) + " "
        result += "\n"
        
        # 当前玩家
        result += f"当前玩家: {"黑" if self.current_player == BLACK else "白"}\n"
        result += f"黑方提子: {self.black_captured}, 白方提子: {self.white_captured}\n"
        result += f"劫争位置: {chr(ord('A') + self.ko[1])}{self.size - self.ko[0] if self.ko[0] < self.size else "无"}\n"
        
        return result
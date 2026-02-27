# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True

import numpy as np
cimport numpy as np
from libc.stdint cimport uint8_t, int32_t
from libc.math cimport tanh
from numpy cimport float64_t

# 棋子状态常量
cdef enum Stone:
    EMPTY = 0
    BLACK = 1
    WHITE = 2

# NNUE 网络参数
cdef int INPUT_SIZE = 19 * 19 * 4  # 19x19棋盘，每个位置4个特征
cdef int HIDDEN_SIZE = 256
cdef int OUTPUT_SIZE = 1

cdef class NNUE:
    """NNUE 神经网络类"""
    
    cdef public int input_size
    cdef public int hidden_size
    cdef public int output_size
    
    # 网络权重
    cdef public float64_t[:, :] w_input_hidden
    cdef public float64_t[:, :] w_hidden_output
    
    # 偏置
    cdef public float64_t[:] b_hidden
    cdef public float64_t[:] b_output
    
    # 激活值缓存
    cdef public float64_t[:] input_activations
    cdef public float64_t[:] hidden_activations
    cdef public float64_t[:] output_activations
    
    def __init__(self, int input_size=INPUT_SIZE, int hidden_size=HIDDEN_SIZE, int output_size=OUTPUT_SIZE):
        """初始化 NNUE 网络"""
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        
        # 初始化权重（随机值）
        self.w_input_hidden = np.random.randn(hidden_size, input_size).astype(np.float64)
        self.w_hidden_output = np.random.randn(output_size, hidden_size).astype(np.float64)
        
        # 初始化偏置（零值）
        self.b_hidden = np.zeros(hidden_size, dtype=np.float64)
        self.b_output = np.zeros(output_size, dtype=np.float64)
        
        # 初始化激活值缓存
        self.input_activations = np.zeros(input_size, dtype=np.float64)
        self.hidden_activations = np.zeros(hidden_size, dtype=np.float64)
        self.output_activations = np.zeros(output_size, dtype=np.float64)
    
    cpdef void extract_features(self, uint8_t[:, :] board, uint8_t current_player):
        """从棋盘提取特征"""
        cdef int size = board.shape[0]
        cdef int x, y, feature_idx
        
        # 清空输入激活值
        for i in range(self.input_size):
            self.input_activations[i] = 0.0
        
        # 提取特征
        for x in range(size):
            for y in range(size):
                feature_idx = (x * size + y) * 4
                
                # 特征1: 当前位置是黑棋
                if board[x, y] == BLACK:
                    self.input_activations[feature_idx] = 1.0
                
                # 特征2: 当前位置是白棋
                if board[x, y] == WHITE:
                    self.input_activations[feature_idx + 1] = 1.0
                
                # 特征3: 当前位置是空，且当前玩家是黑棋
                if board[x, y] == EMPTY and current_player == BLACK:
                    self.input_activations[feature_idx + 2] = 1.0
                
                # 特征4: 当前位置是空，且当前玩家是白棋
                if board[x, y] == EMPTY and current_player == WHITE:
                    self.input_activations[feature_idx + 3] = 1.0
    
    cpdef void forward(self):
        """前向传播"""
        cdef int i, j
        cdef float64_t sum
        
        # 计算隐藏层激活值
        for i in range(self.hidden_size):
            sum = self.b_hidden[i]
            for j in range(self.input_size):
                sum += self.w_input_hidden[i, j] * self.input_activations[j]
            # 使用 tanh 激活函数
            self.hidden_activations[i] = tanh(sum)
        
        # 计算输出层激活值
        for i in range(self.output_size):
            sum = self.b_output[i]
            for j in range(self.hidden_size):
                sum += self.w_hidden_output[i, j] * self.hidden_activations[j]
            # 输出层使用 tanh 激活函数，范围在 [-1, 1] 之间
            self.output_activations[i] = tanh(sum)
    
    cpdef float evaluate(self, uint8_t[:, :] board, uint8_t current_player):
        """评估当前棋盘状态"""
        self.extract_features(board, current_player)
        self.forward()
        return self.output_activations[0]
    
    cpdef void update(self, float learning_rate, float target):
        """反向传播更新权重（简单版本）"""
        cdef int i, j
        cdef float64_t error
        cdef float64_t[:] delta_output = np.zeros(self.output_size, dtype=np.float64)
        cdef float64_t[:] delta_hidden = np.zeros(self.hidden_size, dtype=np.float64)
        
        # 计算输出层误差
        for i in range(self.output_size):
            error = target - self.output_activations[i]
            # tanh 导数：1 - tanh(x)^2
            delta_output[i] = error * (1.0 - self.output_activations[i] * self.output_activations[i])
        
        # 计算隐藏层误差
        for i in range(self.hidden_size):
            error = 0.0
            for j in range(self.output_size):
                error += delta_output[j] * self.w_hidden_output[j, i]
            # tanh 导数
            delta_hidden[i] = error * (1.0 - self.hidden_activations[i] * self.hidden_activations[i])
        
        # 更新输出层权重和偏置
        for i in range(self.output_size):
            self.b_output[i] += learning_rate * delta_output[i]
            for j in range(self.hidden_size):
                self.w_hidden_output[i, j] += learning_rate * delta_output[i] * self.hidden_activations[j]
        
        # 更新输入层权重和偏置
        for i in range(self.hidden_size):
            self.b_hidden[i] += learning_rate * delta_hidden[i]
            for j in range(self.input_size):
                self.w_input_hidden[i, j] += learning_rate * delta_hidden[i] * self.input_activations[j]
    
    def save(self, str filename):
        """保存网络参数"""
        np.savez(filename,
                 w_input_hidden=self.w_input_hidden,
                 w_hidden_output=self.w_hidden_output,
                 b_hidden=self.b_hidden,
                 b_output=self.b_output)
    
    def load(self, str filename):
        """加载网络参数"""
        cdef dict data = np.load(filename)
        
        self.w_input_hidden = data['w_input_hidden']
        self.w_hidden_output = data['w_hidden_output']
        self.b_hidden = data['b_hidden']
        self.b_output = data['b_output']
        
        # 确保激活值缓存大小正确
        self.input_activations = np.zeros(self.input_size, dtype=np.float64)
        self.hidden_activations = np.zeros(self.hidden_size, dtype=np.float64)
        self.output_activations = np.zeros(self.output_size, dtype=np.float64)
    
    cpdef void update_incremental(self, int pos, int feature_type, float64_t delta):
        """增量更新输入特征（NNUE 的核心特性）"""
        cdef int i
        cdef float64_t old_val = self.input_activations[pos]
        cdef float64_t new_val = old_val + delta
        
        # 更新输入激活值
        self.input_activations[pos] = new_val
        
        # 仅更新受影响的隐藏层激活值
        for i in range(self.hidden_size):
            self.hidden_activations[i] += self.w_input_hidden[i, pos] * (new_val - old_val)
        
        # 重新计算输出层
        cdef float64_t sum
        for i in range(self.output_size):
            sum = self.b_output[i]
            for j in range(self.hidden_size):
                sum += self.w_hidden_output[i, j] * self.hidden_activations[j]
            self.output_activations[i] = tanh(sum)
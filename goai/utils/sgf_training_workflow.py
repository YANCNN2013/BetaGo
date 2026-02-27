#!/usr/bin/env python3
"""
SGF数据集下载和训练准备工作流

这个脚本提供了完整的SGF数据集下载、解析和训练准备功能，
帮助用户快速获取围棋对局数据并用于NNUE训练。
"""

import os
import sys
import gzip
import lzma
import zipfile
from pathlib import Path

class SGFWorkflow:
    """SGF数据集工作流管理器"""
    
    def __init__(self, data_dir="data"):
        """初始化工作流"""
        self.data_dir = data_dir
        self.raw_dir = os.path.join(data_dir, "raw")
        self.processed_dir = os.path.join(data_dir, "processed")
        
        # 创建必要的目录
        os.makedirs(self.raw_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        os.makedirs(os.path.join(self.raw_dir, "leela_zero"), exist_ok=True)
    
    def choose_dataset(self):
        """帮助用户选择合适的SGF数据集"""
        print("=== 可用的SGF数据集 ===")
        print()
        print("1. Leela Zero数据集 (推荐)")
        print("   - 位置: https://leela.online-go.com/zero/")
        print("   - 内容: 包含大量高质量计算机对局数据")
        print("   - 大小: 约6.5 GB (26个文件)")
        print("   - 文件: all_1M.sgf.xz 到 all_22M.sgf.xz")
        print("   - 优点: 对局质量高，数量大，适合训练强AI")
        print()
        print("2. 模拟SGF数据集")
        print("   - 内容: 程序生成的随机对局")
        print("   - 大小: 可自定义")
        print("   - 优点: 快速生成，无需下载")
        print("   - 缺点: 对局质量低，不适合训练强AI")
        print()
        print("3. 自定义数据集")
        print("   - 内容: 用户提供的SGF文件")
        print("   - 优点: 可选择特定对局")
        print("   - 缺点: 需要手动获取")
        print()
        
        choice = input("请选择数据集 (1-3): ").strip()
        
        if choice == "1":
            return "leela_zero"
        elif choice == "2":
            return "simulated"
        elif choice == "3":
            return "custom"
        else:
            print("无效选择，默认使用Leela Zero数据集")
            return "leela_zero"
    
    def download_leela_zero(self, max_workers=1):
        """下载Leela Zero SGF数据集"""
        print("=== 下载Leela Zero SGF数据集 ===")
        
        try:
            from goai.utils.download_leela_zero import LeelaZeroDownloader
            downloader = LeelaZeroDownloader(output_dir=os.path.join(self.raw_dir, "leela_zero"))
            
            # 获取文件列表
            file_list = downloader.get_file_list()
            
            # 过滤出SGF文件（排除其他类型文件）
            sgf_files = [f for f in file_list if f["filename"].endswith(".sgf.xz")]
            print(f"找到 {len(sgf_files)} 个SGF文件")
            
            # 询问用户是否下载所有文件
            total_size = sum(f["size"] for f in sgf_files)
            print(f"总大小: {total_size / 1024 / 1024:.2f} MB")
            
            download_all = input("是否下载所有文件? (y/n, 默认: y): ").strip().lower()
            if download_all != "n":
                # 下载所有SGF文件
                for file_info in sgf_files:
                    downloader.download_file(file_info)
                    print()
            else:
                # 让用户选择下载哪些文件
                print("\n可用的SGF文件:")
                for i, file_info in enumerate(sgf_files):
                    size_mb = file_info["size"] / 1024 / 1024
                    print(f"{i+1}. {file_info['filename']} ({size_mb:.2f} MB)")
                
                selection = input("请输入要下载的文件编号 (用逗号分隔, 如: 1,3,5): ").strip()
                selected_indices = [int(idx.strip())-1 for idx in selection.split(",") if idx.strip().isdigit()]
                
                for idx in selected_indices:
                    if 0 <= idx < len(sgf_files):
                        downloader.download_file(sgf_files[idx])
                        print()
            
            print("Leela Zero数据集下载完成！")
            return True
            
        except ImportError:
            print("错误: 未找到Leela Zero下载器")
            print("请先确保已创建 download_leela_zero.py 文件")
            return False
        except Exception as e:
            print(f"下载失败: {e}")
            return False
    
    def generate_simulated_sgf(self, num_games=100):
        """生成模拟SGF数据集"""
        print("=== 生成模拟SGF数据集 ===")
        
        try:
            from goai.utils.generate_sgf_samples import SGFGenerator
            
            output_dir = os.path.join(self.raw_dir, "simulated_sgf")
            os.makedirs(output_dir, exist_ok=True)
            
            generator = SGFGenerator(board_size=19)
            generator.generate_samples(num_samples=num_games, output_dir=output_dir)
            
            print(f"模拟SGF数据集生成完成！")
            print(f"生成了 {num_games} 个模拟对局")
            print(f"文件位置: {output_dir}")
            return True
            
        except ImportError:
            print("错误: 未找到SGF生成器")
            print("请先确保已创建 generate_sgf_samples.py 文件")
            return False
        except Exception as e:
            print(f"生成失败: {e}")
            return False
    
    def extract_compressed_files(self):
        """解压所有压缩的SGF文件"""
        print("=== 解压SGF文件 ===")
        
        # 搜索所有压缩的SGF文件
        compressed_files = []
        
        # 支持的压缩格式
        compressions = {
            ".gz": "gzip",
            ".xz": "xz",
            ".zip": "zip"
        }
        
        # 遍历原始数据目录
        for root, _, files in os.walk(self.raw_dir):
            for file in files:
                if file.endswith(".sgf"):
                    # 已经是解压后的SGF文件
                    continue
                    
                for ext, comp_type in compressions.items():
                    if file.endswith(ext):
                        compressed_files.append({
                            "path": os.path.join(root, file),
                            "type": comp_type
                        })
                        break
        
        print(f"找到 {len(compressed_files)} 个压缩文件")
        
        # 解压每个文件
        extracted_count = 0
        for file_info in compressed_files:
            file_path = file_info["path"]
            comp_type = file_info["type"]
            
            print(f"\n解压: {os.path.basename(file_path)}")
            
            try:
                if comp_type == "gzip":
                    # 解压gzip文件
                    output_path = file_path[:-3]
                    with gzip.open(file_path, "rb") as f_in:
                        with open(output_path, "wb") as f_out:
                            f_out.write(f_in.read())
                
                elif comp_type == "xz":
                    # 解压xz文件
                    output_path = file_path[:-3]
                    with lzma.open(file_path, "rb") as f_in:
                        with open(output_path, "wb") as f_out:
                            f_out.write(f_in.read())
                
                elif comp_type == "zip":
                    # 解压zip文件
                    with zipfile.ZipFile(file_path, "r") as zip_ref:
                        zip_ref.extractall(os.path.dirname(file_path))
                
                print(f"解压成功: {os.path.basename(output_path if comp_type != 'zip' else file_path)}")
                extracted_count += 1
                
            except Exception as e:
                print(f"解压失败: {e}")
        
        print(f"\n解压完成: {extracted_count}/{len(compressed_files)} 个文件成功解压")
        return extracted_count > 0
    
    def collect_sgf_files(self):
        """收集所有SGF文件"""
        print("=== 收集SGF文件 ===")
        
        sgf_files = []
        
        # 遍历原始数据目录
        for root, _, files in os.walk(self.raw_dir):
            for file in files:
                if file.endswith(".sgf"):
                    sgf_files.append(os.path.join(root, file))
        
        print(f"找到 {len(sgf_files)} 个SGF文件")
        
        # 创建SGF文件列表
        sgf_list_path = os.path.join(self.processed_dir, "sgf_files.txt")
        with open(sgf_list_path, "w") as f:
            for sgf_file in sgf_files:
                f.write(f"{sgf_file}\n")
        
        print(f"SGF文件列表已保存到: {sgf_list_path}")
        return sgf_list_path
    
    def process_for_training(self):
        """将SGF文件处理为训练数据格式"""
        print("=== 处理SGF文件为训练数据 ===")
        
        try:
            from goai.utils.sgf_parser import SGFParser
            
            # 收集SGF文件
            sgf_list_path = self.collect_sgf_files()
            
            # 创建解析器
            parser = SGFParser()
            
            # 解析SGF文件
            print("正在解析SGF文件...")
            with open(sgf_list_path, "r") as f:
                sgf_files = [line.strip() for line in f if line.strip()]
            
            # 处理前N个文件作为示例
            sample_size = min(10, len(sgf_files))
            sample_files = sgf_files[:sample_size]
            
            print(f"处理 {sample_size} 个SGF文件作为示例")
            
            for sgf_file in sample_files:
                print(f"处理: {os.path.basename(sgf_file)}")
                try:
                    games = parser.parse_file(sgf_file)
                    print(f"  解析出 {len(games)} 个对局")
                    
                    # 这里可以添加数据预处理逻辑
                    # 例如：转换为NNUE训练所需的特征和标签
                    
                except Exception as e:
                    print(f"  处理失败: {e}")
            
            print("\n示例处理完成！")
            print("要处理所有文件，请使用完整的sgf_parser脚本")
            
            return True
            
        except ImportError:
            print("错误: 未找到SGF解析器")
            print("请先确保已创建 sgf_parser.py 文件")
            return False
        except Exception as e:
            print(f"处理失败: {e}")
            return False
    
    def run_workflow(self):
        """运行完整的工作流"""
        print("=== SGF数据集下载和训练准备工作流 ===")
        print("这个工作流将帮助您获取SGF数据集并准备用于训练")
        print()
        
        # 步骤1: 选择数据集
        dataset_type = self.choose_dataset()
        print()
        
        # 步骤2: 获取数据集
        if dataset_type == "leela_zero":
            self.download_leela_zero()
        elif dataset_type == "simulated":
            num_games = input("请输入要生成的模拟对局数量 (默认: 100): ").strip()
            num_games = int(num_games) if num_games.isdigit() else 100
            self.generate_simulated_sgf(num_games=num_games)
        elif dataset_type == "custom":
            custom_dir = input("请输入自定义SGF文件所在目录: ").strip()
            if os.path.exists(custom_dir):
                # 将自定义文件复制到原始数据目录
                custom_target = os.path.join(self.raw_dir, "custom")
                os.makedirs(custom_target, exist_ok=True)
                
                for file in os.listdir(custom_dir):
                    if file.endswith(".sgf"):
                        src = os.path.join(custom_dir, file)
                        dst = os.path.join(custom_target, file)
                        os.copy2(src, dst)
                print(f"已复制自定义SGF文件到: {custom_target}")
            else:
                print("目录不存在，请手动将SGF文件放入 data/raw/custom/ 目录")
        
        print()
        
        # 步骤3: 解压文件
        if input("是否解压压缩的SGF文件? (y/n, 默认: y): ").strip().lower() != "n":
            self.extract_compressed_files()
        
        print()
        
        # 步骤4: 处理为训练数据
        if input("是否处理SGF文件为训练数据? (y/n, 默认: y): ").strip().lower() != "n":
            self.process_for_training()
        
        print()
        print("=== 工作流完成！ ===")
        print("您现在可以使用处理后的SGF数据来训练NNUE模型了。")
        print("下一步: 使用 goai.engine.nnue.train 模块进行训练")

if __name__ == "__main__":
    # 创建工作流实例
    workflow = SGFWorkflow()
    
    # 运行工作流
    try:
        workflow.run_workflow()
    except KeyboardInterrupt:
        print("\n工作流被中断")
        sys.exit(1)
    except Exception as e:
        print(f"工作流执行失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
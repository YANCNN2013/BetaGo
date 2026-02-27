import os
import requests
import time
from bs4 import BeautifulSoup
from tqdm import tqdm

class LeelaZeroDownloader:
    """下载leela.online-go.com/zero/文件夹的所有内容"""
    
    def __init__(self, base_url="https://leela.online-go.com/zero/", output_dir="data/raw/leela_zero"):
        """初始化下载器"""
        self.base_url = base_url
        self.output_dir = output_dir
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        })
        
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
    
    def get_file_list(self):
        """获取zero文件夹中的所有文件列表"""
        print(f"正在获取 {self.base_url} 中的文件列表...")
        
        try:
            response = self.session.get(self.base_url)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.text, 'html.parser')
            table = soup.find('table')
            if not table:
                print("未找到文件列表")
                return []
            
            file_list = []
            rows = table.find_all('tr')[1:]  # 跳过表头
            
            for row in rows:
                cols = row.find_all('td')
                if len(cols) >= 3:
                    # 获取文件名和链接
                    file_link = cols[0].find('a')
                    if file_link:
                        filename = file_link.text.strip()
                        
                        # 过滤掉目录项
                        if filename == 'Parent directory/':
                            continue
                            
                        file_url = self.base_url + filename
                        
                        # 获取文件大小
                        file_size = cols[1].text.strip()
                        # 转换文件大小为字节
                        size_in_bytes = 0
                        if file_size:
                            if file_size.endswith('M'):
                                size_in_bytes = float(file_size[:-1]) * 1024 * 1024
                            elif file_size.endswith('K'):
                                size_in_bytes = float(file_size[:-1]) * 1024
                            elif file_size.endswith('G'):
                                size_in_bytes = float(file_size[:-1]) * 1024 * 1024 * 1024
                            elif file_size.isdigit():
                                size_in_bytes = int(file_size)
                        
                        # 获取修改日期
                        file_date = cols[2].text.strip()
                        
                        file_list.append({
                            'filename': filename,
                            'url': file_url,
                            'size': size_in_bytes,
                            'size_str': file_size,
                            'date': file_date
                        })
            
            print(f"找到 {len(file_list)} 个文件")
            return file_list
            
        except Exception as e:
            print(f"获取文件列表失败: {e}")
            return []
    
    def download_file(self, file_info, chunk_size=1024*1024):
        """下载单个文件"""
        filename = file_info['filename']
        url = file_info['url']
        file_size = file_info['size']
        
        output_path = os.path.join(self.output_dir, filename)
        
        # 检查文件是否已经存在且大小相同
        if os.path.exists(output_path):
            local_size = os.path.getsize(output_path)
            if abs(local_size - file_size) < 1024:  # 允许1KB的误差
                print(f"文件 {filename} 已经存在且完整，跳过下载")
                return True
            elif local_size < file_size:
                print(f"文件 {filename} 已经存在但不完整，继续下载（已有 {local_size/1024/1024:.2f} MB）")
                headers = {'Range': f'bytes={local_size}-'}
                mode = 'ab'
            else:
                print(f"文件 {filename} 已经存在但大小异常，重新下载")
                headers = None
                mode = 'wb'
        else:
            headers = None
            mode = 'wb'
        
        try:
            response = self.session.get(url, headers=headers, stream=True, timeout=30)
            response.raise_for_status()
            
            # 获取文件总大小（如果是断点续传，需要加上已下载的大小）
            if headers:
                total_size = file_size
                initial_bytes = local_size
            else:
                total_size = int(response.headers.get('content-length', 0))
                initial_bytes = 0
            
            print(f"开始下载 {filename} (总大小: {total_size/1024/1024:.2f} MB)")
            
            with open(output_path, mode) as f:
                # 使用tqdm显示下载进度
                with tqdm(total=total_size, initial=initial_bytes, unit='B', unit_scale=True, desc=filename) as pbar:
                    for chunk in response.iter_content(chunk_size=chunk_size):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))
            
            # 验证下载的文件大小
            final_size = os.path.getsize(output_path)
            if abs(final_size - total_size) < 1024:
                print(f"文件 {filename} 下载完成！")
                return True
            else:
                print(f"文件 {filename} 下载不完整 (期望: {total_size}, 实际: {final_size})")
                return False
                
        except requests.exceptions.RequestException as e:
            print(f"下载文件 {filename} 时发生网络错误: {e}")
            return False
        except Exception as e:
            print(f"下载文件 {filename} 时发生错误: {e}")
            return False
    
    def download_all(self, max_workers=1):
        """下载所有文件"""
        print("=== 开始下载 Leela Zero 数据集 ===")
        
        # 获取文件列表
        file_list = self.get_file_list()
        if not file_list:
            print("没有找到可下载的文件")
            return False
        
        # 统计总文件大小
        total_size = sum(file['size'] for file in file_list)
        print(f"总文件大小: {total_size/1024/1024:.2f} MB")
        
        # 下载所有文件
        success_count = 0
        failed_count = 0
        
        # 如果max_workers为1，则顺序下载
        if max_workers == 1:
            for file_info in file_list:
                if self.download_file(file_info):
                    success_count += 1
                else:
                    failed_count += 1
                print()
        else:
            # 使用多线程下载
            from concurrent.futures import ThreadPoolExecutor
            
            print(f"使用 {max_workers} 个线程下载")
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                results = list(executor.map(self.download_file, file_list))
                
            success_count = sum(results)
            failed_count = len(results) - success_count
        
        print("=== 下载完成！ ===")
        print(f"成功下载: {success_count} 个文件")
        print(f"下载失败: {failed_count} 个文件")
        
        return success_count > 0

if __name__ == "__main__":
    # 安装tqdm库用于进度显示
    try:
        import tqdm
    except ImportError:
        print("正在安装tqdm库...")
        import subprocess
        import sys
        subprocess.check_call([sys.executable, "-m", "pip", "install", "tqdm"])
        print("tqdm库安装完成")
    
    # 创建下载器
    downloader = LeelaZeroDownloader()
    
    # 开始下载所有文件（使用1个线程）
    downloader.download_all(max_workers=1)
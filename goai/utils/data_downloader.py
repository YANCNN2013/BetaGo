import os
import requests
import zipfile
import tarfile
from io import BytesIO

class GoDataDownloader:
    """围棋对局数据下载器"""
    
    def __init__(self, data_dir="data/raw"):
        """初始化下载器"""
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
    
    def download_kifu_repo(self, url="https://www.u-go.net/gamerecords/gogod1989-2001sgf.zip"):
        """下载Kifu Repository数据集"""
        print("正在下载 Kifu Repository 数据集...")
        
        # 尝试多个备用URL
        urls = [
            "https://www.u-go.net/gamerecords/gogod1989-2001sgf.zip",
            "https://u-go.net/gamerecords/gogod1989-2001sgf.zip",
            "https://gogodonline.co.uk/sample.zip"  # GoGoD免费样本
        ]
        
        for try_url in urls:
            try:
                print(f"尝试从 {try_url} 下载...")
                response = requests.get(try_url, stream=True, timeout=30)
                response.raise_for_status()
                
                # 保存文件
                filename = os.path.join(self.data_dir, "kifu_repo.zip")
                with open(filename, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)
                
                # 解压文件
                print("正在解压 Kifu Repository 数据集...")
                with zipfile.ZipFile(filename, 'r') as zip_ref:
                    zip_ref.extractall(os.path.join(self.data_dir, "kifu_repo"))
                
                print("Kifu Repository 数据集下载完成！")
                return True
            except Exception as e:
                print(f"从 {try_url} 下载失败: {e}")
                continue
        
        print("所有URL都尝试失败，Kifu Repository 数据集下载失败！")
        return False
    
    def download_go4go_sample(self):
        """下载Go4Go样本数据集"""
        print("正在下载 Go4Go 样本数据集...")
        
        # 由于Go4Go网站可能需要登录或有访问限制，这里提供一些替代的免费SGF数据源
        urls = [
            # 使用GitHub上的公开SGF文件
            "https://raw.githubusercontent.com/leela-zero/leela-zero/master/autogtp/test.sgf",
            "https://raw.githubusercontent.com/gcp/leela-zero/master/tests/regression/2017-12-29-1.sgf",
            "https://raw.githubusercontent.com/gcp/leela-zero/master/tests/regression/2017-12-29-2.sgf",
            "https://raw.githubusercontent.com/gcp/leela-zero/master/tests/regression/2017-12-29-3.sgf",
            "https://raw.githubusercontent.com/gcp/leela-zero/master/tests/regression/2017-12-29-4.sgf"
        ]
        
        output_dir = os.path.join(self.data_dir, "go4go_sample")
        os.makedirs(output_dir, exist_ok=True)
        
        success_count = 0
        for i, url in enumerate(urls):
            try:
                print(f"尝试下载样本 {i+1} 从 {url}...")
                response = requests.get(url, timeout=10)
                response.raise_for_status()
                
                filename = os.path.join(output_dir, f"game_{i+1}.sgf")
                with open(filename, 'wb') as f:
                    f.write(response.content)
                
                success_count += 1
                print(f"成功下载样本 {i+1}！")
            except Exception as e:
                print(f"下载样本 {i+1} 失败: {e}")
                continue
        
        print(f"Go4Go 样本数据集下载完成，成功下载 {success_count} 个文件！")
        return success_count > 0
    
    def download_leela_zero_weights(self):
        """下载Leela Zero的预训练权重（可选）"""
        print("正在下载 Leela Zero 预训练权重...")
        
        # 注意：Leela Zero的权重文件格式已经改变，不再是tar.gz格式
        # 现在直接是文本格式的权重文件
        url = "https://zero.sjeng.org/best-network"
        try:
            print(f"尝试从 {url} 下载...")
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            
            # 保存文件
            output_dir = os.path.join(self.data_dir, "leela_zero_weights")
            os.makedirs(output_dir, exist_ok=True)
            filename = os.path.join(output_dir, "best-network.txt")
            
            with open(filename, 'wb') as f:
                f.write(response.content)
            
            print("Leela Zero 预训练权重下载完成！")
            return True
        except Exception as e:
            print(f"下载 Leela Zero 预训练权重失败: {e}")
            print("提示：Leela Zero 权重对于当前的 NNUE 训练不是必需的，可以跳过这一步。")
            return False
    
    def download_all(self):
        """下载所有可用的数据集"""
        print("=== 开始下载所有围棋数据集 ===")
        
        results = []
        kifu_success = self.download_kifu_repo()
        go4go_success = self.download_go4go_sample()
        leela_success = self.download_leela_zero_weights()
        
        results.extend([kifu_success, go4go_success, leela_success])
        
        # 如果Go4Go样本下载失败，生成模拟的SGF文件
        if not go4go_success:
            print("\n=== 外部SGF数据源不可用，正在生成模拟SGF样本 ===")
            try:
                from .generate_sgf_samples import SGFGenerator
                generator = SGFGenerator(board_size=19)
                generator.generate_samples(num_samples=50, output_dir="data/raw/sgf_samples")
                print("模拟SGF样本生成成功！")
                results.append(True)  # 添加生成成功的结果
            except Exception as e:
                print(f"生成模拟SGF样本失败: {e}")
        
        print("=== 数据集下载完成！ ===")
        return any(results)

if __name__ == "__main__":
    downloader = GoDataDownloader()
    downloader.download_all()
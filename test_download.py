from goai.utils.download_leela_training import LeelaTrainingDownloader

# 创建下载器实例
downloader = LeelaTrainingDownloader()

# 测试获取文件列表
file_list = downloader.get_file_list()

# 打印前5个文件信息
print('\n=== 前5个文件信息 ===')
for file in file_list[:5]:
    size_gb = file['size'] / 1024 / 1024 / 1024
    print(f'文件名: {file["filename"]}')
    print(f'大小: {size_gb:.2f} GB')
    print(f'日期: {file["date"]}')
    print(f'URL: {file["url"]}')
    print()

# 过滤掉目录项，只保留实际的文件
actual_files = [file for file in file_list if file['filename'] != 'Parent directory/']

# 查找最小的文件进行测试下载
if actual_files:
    smallest_file = min(actual_files, key=lambda x: x['size'])
    size_mb = smallest_file['size'] / 1024 / 1024
    print(f'=== 最小的文件信息 (用于测试) ===')
    print(f'文件名: {smallest_file["filename"]}')
    print(f'大小: {size_mb:.2f} MB')
    print(f'日期: {smallest_file["date"]}')
    print()
    
    # 测试下载最小的文件
    print('=== 开始测试下载最小的文件 ===')
    success = downloader.download_file(smallest_file, chunk_size=1024*1024)
    if success:
        print('测试下载成功！')
    else:
        print('测试下载失败！')
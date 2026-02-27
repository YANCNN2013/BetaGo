from goai.utils.download_leela_zero import LeelaZeroDownloader

# 创建下载器实例
downloader = LeelaZeroDownloader()

# 测试获取文件列表
print("=== 获取文件列表 ===")
file_list = downloader.get_file_list()

# 打印所有文件信息
print('\n=== 所有文件信息 ===')
for file in file_list:
    size_mb = file['size'] / 1024 / 1024
    print(f'文件名: {file["filename"]}')
    print(f'大小: {size_mb:.2f} MB ({file["size_str"]})')
    print(f'日期: {file["date"]}')
    print(f'URL: {file["url"]}')
    print()

# 查找最小的文件进行测试下载
if file_list:
    smallest_file = min(file_list, key=lambda x: x['size'])
    size_mb = smallest_file['size'] / 1024 / 1024
    print(f'=== 最小的文件信息 (用于测试) ===')
    print(f'文件名: {smallest_file["filename"]}')
    print(f'大小: {size_mb:.2f} MB ({smallest_file["size_str"]})')
    print(f'日期: {smallest_file["date"]}')
    print()
    
    # 测试下载最小的文件
    print('=== 开始测试下载最小的文件 ===')
    success = downloader.download_file(smallest_file, chunk_size=1024*1024)
    if success:
        print('测试下载成功！')
    else:
        print('测试下载失败！')
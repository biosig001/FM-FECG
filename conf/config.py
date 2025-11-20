from yacs.config import CfgNode as CN

config = CN()

# 数据路径
data_root = "/home/czq/python/data"
config.ADFECGDB = f"{data_root}/fecg/adfecgdb"

# 结果路径
config.RESULT = "/home/czq/python/resource/2025/fecg/fecg_flow"

# 数据集 & 预处理
config.db = "addb"
config.aecg_channel = [0, 1, 2, 3]
config.seg_len = 1000
config.fs = 200
config.filter = [7.5, 75]

# 运行参数
config.train = True
config.test_idx = 0

# 评估
config.seed = 1
config.qrs_thr = 30


def cfg():
    return config

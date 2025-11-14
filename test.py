import os
path = r"F:\chk\哨兵2号数据\指数数据统一尺度\NDVI_NDWII_MNDWI_BSI_2M.dat"
print("exists:", os.path.exists(path))
print("isfile:", os.path.isfile(path))

print(os.path.exists(r"F:\chk"))
print(os.listdir(r"F:\chk"))

print(os.path.exists(r"F:\chk\哨兵2号数据"))
print(os.listdir(r"F:\chk\哨兵2号数据"))

print(os.path.exists(r"F:\chk\哨兵2号数据\指数数据统一尺度"))
print(os.listdir(r"F:\chk\哨兵2号数据\指数数据统一尺度"))
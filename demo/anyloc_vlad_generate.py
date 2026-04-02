# Generate VLAD global descriptors using AnyLoc-DINOv2
"""
    Ensure that this repository is cloned.
    
    We'll use the CityCenter dataset as an example [1]. The dataset
    will be downloaded automatically if `use_example` is set to True.
    Don't change the defaults (except `out_dir`) for the example 
    dataset.
    
    To use a custom dataset, set `use_example` to False and ensure
    that the input directory contains the images. The images should
    be in a single folder and the folder should contain only the
    images.
    
    [1]: https://www.robots.ox.ac.uk/~mobile/IJRR_2008_Dataset/
"""

# %%
import torch
from torchvision import transforms as tvf
from torchvision.transforms import functional as T
from PIL import Image
import numpy as np
import tyro
import os
import sys
import glob
import natsort
from tqdm.auto import tqdm
from dataclasses import dataclass
from onedrivedownloader import download
from utilities import od_down_links
from typing import Literal, Union
# DINOv2 imports
from utilities import DinoV2ExtractFeatures
from utilities import VLAD

# 定义命令行参数 
# %%
@dataclass # @dataclass 表示 LocalArgs 是一个数据类，带默认值的字段会自动生成 __init__ 等，便于作为配置对象使用
class LocalArgs:
    # If True, the example dataset will be downloaded
    use_example: bool = True
    """
        If True, the example dataset will be downloaded. If False,
        then the input directory should contain the images (user is
        expected to arrange it).
    """
    # Input directory containing images 输入图片所在目录，用自定义数据时要改成你的图片文件夹路径
    in_dir: str = "./data/CityCenter/Images"
    # Image file extension
    imgs_ext: str = "jpg" 
    # Output directory where global descriptors will be stored 生成的全局描述子要保存到的目录
    out_dir: str = "./data/CityCenter/GD_Images" 
    # Maximum edge length (expected) across all images (GPU OOM) 允许的图片最长边，超过的图会按比例缩小到最长边等于该值
    max_img_size: int = 1024 
    # Use the OneDrive mirror for example 仅当 use_example=True 时有效。为 True 时从 OneDrive 镜像下载示例数据；为 False 时从原始源（用 wget）下载
    use_od_example: bool = True
    # Use only the first-N images (for testing). Use all if 'None'. 只处理前 N 张图片，用于快速试跑
    first_n: Union[int, None] = None
    # Domain to use for loading VLAD cluster centers 用来选 VLAD 词汇表子目录，必须是 "aerial"、"indoor"、"urban" 之一
    domain: Literal["aerial", "indoor", "urban"] = "urban"
    # Number of clusters (cluster centers for VLAD) - read from cache VLAD 的聚类数量，必须和已下载的 cache 里 c_centers.pt 的聚类数一致（当前提供的 cache 是 32）
    num_c: int = 32


# %%
# Download the cache (if doesn't exist)
def download_cache():
    '''
    确保运行脚本时本地有 VLAD 所需的 cache 缓存(主要是预训练好的聚类中心等)
    '''
    l = od_down_links["cache"]  # Link
    if os.path.isdir("./cache"):
        print("Cache folder already exists!")
    else:
        print("Downloading the cache folder")
        download(l, filename="cache.zip", unzip=True, unzip_path="./")
        print("Cache folder downloaded")


# Download the testing dataset
def download_test_data(use_odrive:bool):
    if use_odrive:
        print("Downloading images from OneDrive ...")
        imgs_link = od_down_links["test_imgs_od"]
        download(imgs_link, "./data/CityCenter/Images.zip", unzip=True, unzip_path="./data/CityCenter")
        print("Download and extraction of images from OneDrive completed")
    else:
        print("Downloading from original source")
        imgs_link = od_down_links["test_imgs"]
        if os.path.isdir("./data/CityCenter"):
            print("Directory already exists")
        else:
            os.makedirs("./data/CityCenter")
            print("Directory created")
        os.system(f"wget {imgs_link} -O ./data/CityCenter/Images.zip")
        print("Extraction completed")
    print("Dataset is ready to test")


# %%
def main(largs: LocalArgs):
    # 在准备好数据和缓存后，用DINOv2 Vit 提取patch特征，再用VLAD聚成全局向量并逐张保存
    # Basic utilities
    _ex = lambda x: os.path.realpath(os.path.expanduser(x))
    
    # Ensure that cache and data is there
    download_cache()
    if largs.use_example:
        print("Using the example dataset")
        download_test_data(use_odrive=largs.use_od_example)
    else:
        print("Using the custom dataset")
    
    # Program parameters
    save_dir = _ex(largs.out_dir)
    device = torch.device("cuda")

    # 从命令行中取出 VLAD 图像尺寸等信息
    num_c: int = largs.num_c # VLAD 的聚类数量
    # domain 数据集类型，部署场景
    domain = largs.domain
    # 图像最长边，超过则会缩放
    max_img_size: int = largs.max_img_size
    # Ensure inputs are fine
    if not os.path.isdir(save_dir):
        os.makedirs(save_dir)
        print(f"Creating directory: {save_dir}")
    else:
        print("Save directory already exists, overwriting possible!")
    
    # Load the DINO extractor model
    # Dino_v2 超参 (parameters)
    desc_layer: int = 31 # 从 ViT 里第 31 个 block取中间表示
    # DINOv2 的 attention 里 Q/K/V 三路里，取 Value 这一路在指定层上的输出，再按 patch 拆成描述子
    # 可选还有 "query"、"key"、"token"：前三个对应 attention 的 Q/K/V hook，"token" 则是该 block 的常规前向输出
    desc_facet: Literal["query", "key", "value", "token"] = "value"
    # dinov2 文件在 `.cache\torch\hub\checkpoints`
    extractor = DinoV2ExtractFeatures("dinov2_vitg14", desc_layer,
        desc_facet, device=device)
    
    # ToTensor()：PIL / HWC uint8 → CHW float [0,1], [高宽通道、0～255 整数]变成[通道高宽、0～1 浮点]
    # Normalize(mean=..., std=...)：ImageNet 标准归一化，与 DINOv2 预训练常用设定一致
    base_tf = tvf.Compose([ # Base image transformations
        tvf.ToTensor(),
        tvf.Normalize(mean=[0.485, 0.456, 0.406], 
                        std=[0.229, 0.224, 0.225])
    ])
    
    # VLAD object (load cache)
    # 拼路径
    cache_dir = _ex("./cache")
    ext_specifier = f"dinov2_vitg14/"\
            f"l{desc_layer}_{desc_facet}_c{num_c}"
    c_centers_file = os.path.join(cache_dir, "vocabulary", 
            ext_specifier, domain, "c_centers.pt")
    assert os.path.isfile(c_centers_file), "Vocabulary not cached!"
    # VLAD 聚类中心缓存文件
    print(f"--> VLAD cluster centers file: {c_centers_file}")
    c_centers = torch.load(c_centers_file)
    assert c_centers.shape[0] == num_c, "Wrong number of clusters!"

    # Main VLAD object
    # desc_dim=None 先不写特征维度，后面从缓存中心矩阵自动推断
    vlad = VLAD(num_c, desc_dim=None, 
        cache_dir=os.path.dirname(c_centers_file))
    vlad.fit(None)  # 不用新数据训练，而是从缓存中心读取已有聚类中心
    
    # Global descriptor generation
    imgs_dir = _ex(largs.in_dir)
    assert os.path.isdir(imgs_dir), "Input directory doesn't exist!"
    # 读取输入图像 only .jpg; natsorted:自然排序(1,2,10)
    img_fnames = glob.glob(f"{imgs_dir}/*.jpg")
    img_fnames = natsort.natsorted(img_fnames)

    if largs.first_n is not None:
        img_fnames = img_fnames[:largs.first_n]

    # 按顺序遍历 img_fnames 中的所有路径，tqdm 显示进度条
    for img_fname in tqdm(img_fnames):
        # DINO features
        with torch.no_grad(): # 推理模式，不构建梯度图
            pil_img = Image.open(img_fname).convert('RGB')
            img_pt = base_tf(pil_img).to(device) # 转换成张量 + normalize,再放到 device
            # 按最大边缩放
            if max(img_pt.shape[-2:]) > max_img_size:
                c, h, w = img_pt.shape
                # Maintain aspect ratio
                if h == max(img_pt.shape[-2:]):
                    w = int(w * max_img_size / h)
                    h = max_img_size
                else:
                    h = int(h * max_img_size / w)
                    w = max_img_size
                print(f"To {(h, w) =}")
                img_pt = T.resize(img_pt, (h, w), 
                        interpolation=T.InterpolationMode.BICUBIC)
                print(f"Resized {img_fname} to {img_pt.shape = }")

            # Make image patchable (14, 14 patches) 裁剪到14的倍数，适配  ViT-G/14 的 patch 网格
            c, h, w = img_pt.shape
            h_new, w_new = (h // 14) * 14, (w // 14) * 14
            # CenterCrop：从图像中心裁剪14倍数的固定大小区域
            # [None, ...]：增加一个 batch 维度，变成 [1, c, h_new, w_new]
            img_pt = tvf.CenterCrop((h_new, w_new))(img_pt)[None, ...]

            # Extract descriptor
            # 把 img_pt [1, C, H, W] 送进 DINOv2前向推理并取中间层特征, 在第31层通过hook抓取value分支输出，返回patch描述子张量
            ret = extractor(img_pt) # [1, num_patches, desc_dim]


        # VLAD global descriptor
        # ret 原本是 [1, num_patches, desc_dim]（batch=1），先移到 CPU，再去掉 batch 维，变成 [num_patches, desc_dim]
        # gd = vlad.generate(...) 把这一张图的 patch 描述子聚合成 1 条全局向量，形状是 [agg_dim]（通常 agg_dim = num_c * desc_dim）
        gd = vlad.generate(ret.cpu().squeeze()) # VLAD:  [agg_dim]
        # 把 torch tensor 转成 numpy，并加一个前导维，变为 [1, agg_dim]
        gd_np = gd.numpy()[np.newaxis, ...] # shape: [1, agg_dim]
        # foo.jpg 会保存成 foo.jpg.npy
        # patch 特征 → VLAD 全局向量 → 转 numpy → 存盘
        np.save(f"{save_dir}/{os.path.basename(img_fname)}.npy",
                gd_np)


# %%
if __name__ == "__main__" and "ipykernel" not in sys.argv[0]:
    args = tyro.cli(LocalArgs, description=__doc__)
    main(args)
    print("Exiting program")
    exit(0)


# %%

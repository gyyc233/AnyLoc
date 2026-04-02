# Doing VLAD with Dino V2 descriptors
"""
    Basic idea is to explore the layers and facets of Dino-v2 and do
    VLAD over them.
"""


# %%
import os
import sys
from pathlib import Path
# Set the './../' from the script folder
dir_name = None
try:
    dir_name = os.path.dirname(os.path.realpath(__file__))
except NameError:
    print('WARN: __file__ not found, trying local')
    dir_name = os.path.abspath('')
lib_path = os.path.realpath(f'{Path(dir_name).parent}')
# Add to path
if lib_path not in sys.path:
    print(f'Adding library path: {lib_path} to PYTHONPATH')
    sys.path.append(lib_path)
else:
    print(f'Library path {lib_path} already in PYTHONPATH')


# %%

import torch
from torch.nn import functional as F
from torchvision import transforms as T
from PIL import Image
import numpy as np
import tyro
from dataclasses import dataclass, field
from utilities import VLAD, get_top_k_recall, seed_everything, \
        reduce_pca
import einops as ein
# import wandb
import matplotlib.pyplot as plt
import time
import joblib
import traceback
from tqdm.auto import tqdm
from dvgl_benchmark.datasets_ws import BaseDataset
from configs import ProgArgs, prog_args, BaseDatasetArgs, \
        base_dataset_args, device
from typing import Union, Literal, Tuple, List, Optional
from utilities import DinoV2ExtractFeatures
from custom_datasets.baidu_dataloader import Baidu_Dataset
from custom_datasets.oxford_dataloader import Oxford
from custom_datasets.gardens import Gardens
from custom_datasets.aerial_dataloader import Aerial
from custom_datasets.hawkins_dataloader import Hawkins
from custom_datasets.vpair_dataloader import VPAir
from custom_datasets.laurel_dataloader import Laurel
from custom_datasets.eiffel_dataloader import Eiffel
from custom_datasets.vpair_distractor_dataloader import VPAir_Distractor


# %%
@dataclass
class LocalArgs:
    # Program arguments (dataset directories and wandb)
    prog: ProgArgs = ProgArgs(wandb_proj="Dino-v2-Descs", 
        wandb_group="VLAD-Descs")
    # BaseDataset arguments 传给 BaseDataset 的基础数据集参数
    bd_args: BaseDatasetArgs = base_dataset_args
    # Experiment identifier (None = don't use) 实验标识符，None 表示不使用,给字符串时会存到 cache_dir/experiments/<exp_id>/...
    exp_id: Union[str, None] = None
    # Dino parameters
    # Model type DINOv2 backbone 选择,默认最轻的vit-s
    model_type: Literal["dinov2_vits14", "dinov2_vitb14", 
            "dinov2_vitl14", "dinov2_vitg14"] = "dinov2_vits14"
    """
        Model for Dino-v2 to use as the base model.
    """
    # PCA (dimensionality reduction for global descriptors) 全局 VLAD 向量可选 PCA 降维；None 表示不降维
    pca_dim_reduce: Union[int, None] = None
    """
        Dimensionality reduction for global descriptors. If None, no 
        PCA is used.
    """
    pca_whitening: bool = True
    """
        Whitening for PCA. Only when `pca_dim_reduce` is not None. pca_whitening 仅在启用 PCA 时生效
    """
    # Number of clusters for VLAD VLAD聚类中心数量8,直接影响最终维度：VLAD_dim = num_clusters * desc_dim
    num_clusters: int = 8
    # Layer for extracting Dino feature (descriptors) 从 DINOv2 哪一层、哪种 token/facet 取局部描述子（默认 layer=11, facet=key）
    desc_layer: int = 11
    # Facet for extracting descriptors
    desc_facet: Literal["query", "key", "value", "token"] = "key"
    # Dataset split for VPR (BaseDataset) 数据划分（train/test/val），默认 test
    data_split: Literal["train", "test", "val"] = "test"

    # 采样步长，1表示不采样
    # Sub-sample query images (RAM or VRAM constraints) (1 = off) 查询帧图像下标
    sub_sample_qu: int = 1
    # Sub-sample database images (RAM or VRAM constraints) (1 = off) 数据库帧图像下标
    sub_sample_db: int = 1
    # Sub-sample database images for VLAD clustering only 数据库帧图像下标（仅用于聚类）
    sub_sample_db_vlad: int = 1
    """
        Use sub-sampling for creating the VLAD cluster centers. Use
        this to reduce the RAM usage during the clustering process.
        Unlike `sub_sample_qu` and `sub_sample_db`, this is only used
        for clustering and not for the actual VLAD computation.
    """
    # Values for top-k (for monitoring) 默认1-20
    top_k_vals: List[int] = field(default_factory=lambda:\
                                list(range(1, 21, 1)))
    # Show a matplotlib plot for recalls 是否绘制召回曲线
    show_plot: bool = False
    # Use hard or soft descriptor assignment for VLAD VLAD 分配方式（硬分配/软分配）
    vlad_assignment: Literal["hard", "soft"] = "hard"
    # Softmax temperature for VLAD (soft assignment only)
    vlad_soft_temp: float = 1.0
    # Caching configuration 是否缓存 VLAD 描述子
    cache_vlad_descs: bool = False
    # 对「评测子集里的 query」打印 / 可视化 Top-K 检索（下标 i 对应 sub_sample_qu 后的第 i 条 query，与 qu_vlads 第 i 行一致）
    query_eval_indices: Optional[List[int]] = None
    query_detail_topk: int = 5
    # 为 True 时将拼图保存到 {cache_dir}/query_retrieval_viz/query_eval_{i}_top{k}.png
    save_query_viz: bool = False


def _query_retrieval_report(
        largs: LocalArgs,
        vpr_ds: BaseDataset,
        dists: np.ndarray,
        indices: np.ndarray) -> None:
    """对指定评测 query 行打印 Top-K 库图路径；可选保存 query + Top-K 拼图。"""
    if not largs.query_eval_indices:
        return
    num_db = vpr_ds.database_num
    db_idx_arr = np.arange(0, num_db, largs.sub_sample_db)
    qu_idx_arr = np.arange(num_db, len(vpr_ds), largs.sub_sample_qu)
    n_qu = len(qu_idx_arr)
    img_paths = vpr_ds.get_image_paths()
    gt_all = vpr_ds.soft_positives_per_query
    k_show = min(largs.query_detail_topk, int(indices.shape[1]))
    if k_show < 1:
        print("[query-detail] query_detail_topk must be >= 1")
        return
    save_root = None
    if largs.save_query_viz:
        save_root = os.path.join(
                os.path.realpath(os.path.expanduser(str(largs.prog.cache_dir))),
                "query_retrieval_viz")
        os.makedirs(save_root, exist_ok=True)
    print("\n----- Query retrieval detail (eval indices / dataset paths) -----")
    for qi in largs.query_eval_indices:
        if qi < 0 or qi >= n_qu:
            print(f"[query-detail] Skip invalid eval index {qi} (valid 0..{n_qu - 1})")
            continue
        ds_q = int(qu_idx_arr[qi])
        q_path = img_paths[ds_q]
        gt_row = gt_all[qi * largs.sub_sample_qu]
        gt_set = np.asarray(gt_row).astype(np.int64).reshape(-1)
        print(f"\n========== Query eval#{qi} | dataset_idx={ds_q} ==========")
        print(f"  Path: {q_path}")
        for rank in range(k_show):
            db_row = int(indices[qi, rank])
            dist = float(dists[qi, rank])
            full_db_idx = int(db_idx_arr[db_row])
            db_path = img_paths[full_db_idx]
            in_gt = bool(np.any(gt_set == full_db_idx))
            marker = "  [GT]" if in_gt else ""
            print(f"  Rank {rank + 1}: db_idx={full_db_idx} sim={dist:.4f}{marker}")
            print(f"           {db_path}")
        if save_root is not None:
            fig, axes = plt.subplots(1, 1 + k_show,
                    figsize=(3.6 * (1 + k_show), 3.8))
            axes[0].imshow(Image.open(q_path).convert("RGB"))
            axes[0].set_title(f"Q eval#{qi}\n{os.path.basename(q_path)}", fontsize=8)
            axes[0].axis("off")
            for rank in range(k_show):
                db_row = int(indices[qi, rank])
                full_db_idx = int(db_idx_arr[db_row])
                db_path = img_paths[full_db_idx]
                ax = axes[rank + 1]
                ax.imshow(Image.open(db_path).convert("RGB"))
                in_gt = bool(np.any(gt_set == full_db_idx))
                ax.set_title(
                        f"#{rank + 1} db{full_db_idx}\n{dists[qi, rank]:.3f}"
                        + (" [GT]" if in_gt else ""),
                        fontsize=8)
                ax.axis("off")
                color = "green" if in_gt else "tomato"
                for spine in ax.spines.values():
                    spine.set_edgecolor(color)
                    spine.set_linewidth(3 if in_gt else 2)
            fig.tight_layout()
            out_p = os.path.join(save_root,
                    f"query_eval_{qi}_top{k_show}.png")
            fig.savefig(out_p, dpi=150, bbox_inches="tight")
            plt.close(fig)
            print(f"  Saved figure: {out_p}")
    print("----- End query retrieval detail -----\n")


# %%
# ---------------- Functions ----------------
@torch.no_grad()
def build_vlads(largs: LocalArgs, vpr_ds: BaseDataset, 
            verbose: bool=True,vpr_distractor_ds: BaseDataset=None) \
            -> Tuple[torch.Tensor, torch.Tensor]:
    """
        Build VLAD vectors for database and query images. 为 数据库图像 和 查询图像 各生成一批 VLAD 全局向量
        
        Parameters:
        - largs: LocalArgs  Local arguments for the file
        - vpr_ds: BaseDataset   The dataset containing database and 
                                query images
        - verbose: bool     Prints progress if True 要不要打印详细日志、要不要显示进度条
        
        Returns:
        - db_vlads:     VLAD descriptors of database of shape 
                        [n_db, vlad_dim]
                        - n_db: Number of database images
                        - vlad_dim: num_clusters * d_dim
                            - d_dim: Descriptor dimensionality
                            - num_clusters: Number of clusters
        - qu_vlads:     VLAD descriptors of queries of shape 
                        [n_qu, vlad_dim], 'n_qu' is num. of queries
    """
    cache_dir = None
    # 路径在 prog.cache_dir 下按 数据集名 + 模型 + facet + 层 + 聚类数 分目录
    if largs.cache_vlad_descs:
        cache_dir = f"{largs.prog.cache_dir}/vlad_descs/Dino/" \
                    f"{largs.prog.vg_dataset_name}/" \
                    f"{largs.model_type}-{largs.desc_facet}-" \
                    f"L{largs.desc_layer}-C{largs.num_clusters}"
        print(f"Using cache directory: {cache_dir}")
    
    # 1. 聚类与聚合策略（VLAD）局部描述子从哪来（DINOv2）
    # num_clusters（聚类数 / 词表大小）
    # None：初始不注入外部中心，后面由 vlad.fit(...) 或 fit(None)（读缓存）决定中心从哪来
    # vlad_mode / soft_temp：硬分配或软分配及软分配温度
    # cache_dir：有值时，VLAD 内部可在 generate_multi 等路径上按图片名读写已算好的 VLAD，加速重复跑
    vlad = VLAD(largs.num_clusters, None, 
            vlad_mode=largs.vlad_assignment, 
            soft_temp=largs.vlad_soft_temp, cache_dir=cache_dir)
    
    # Load Dino feature extractor model
    # model_type 加载对应 DINOv2 ViT
    # desc_layer / desc_facet 决定从哪一层、Q/K/V 还是 token 取向量
    # device 来自 configs，特征在 GPU 上算（后面 extract_patch_descriptors 里会把结果 .cpu() 再拼 batch）
    dino = DinoV2ExtractFeatures(largs.model_type, largs.desc_layer,
                largs.desc_facet, device=device)
    if verbose:
        print("Dino model loaded")
    
    # build_vlads 里的内层函数：给定一批数据集下标 indices，逐张图跑 DINOv2，返回 所有图的 patch 描述子张量
    def extract_patch_descriptors(indices, use_distractor:bool=False):
        patch_descs = []
        # For VPAir (only ViT-G, to prevent RAM OOM)
        # if use_distractor:
        #     patch_descs = torch.empty(10000, 2394, 1536)
        for i in tqdm(indices, disable=not verbose):
            if use_distractor: # 使用干扰项
                img = vpr_distractor_ds[i][0].to(device)
            else:
                # 从主数据集中 vpr_ds[i][0] 取张量
                img = vpr_ds[i][0].to(device)
            c, h, w = img.shape
            h_new, w_new = (h // 14) * 14, (w // 14) * 14
            # 在 原图中心裁出 h_new × w_new
            # 在维度 0 插入长度为 1 的维度，把 [C,H',W'] 变成 [1,C,H',W']，符合 dino 期望的 batch 输入
            img_in = T.CenterCrop((h_new, w_new))(img)[None, ...]
            # 前向一次，得到该图的 patch 描述子 [1, num_patches, dim]
            ret = dino(img_in)
            # For VPAir (only ViT-G, to prevent RAM OOM)
            # if use_distractor:
            #     patch_descs[i] = ret.cpu()
            # else:
            #     patch_descs.append(ret.cpu())
            patch_descs.append(ret.cpu())
        # For VPAir (only ViT-G, to prevent RAM OOM)
        # if not use_distractor:
        #     patch_descs = torch.cat(patch_descs, dim=0) # [N, n_p, d_dim]
        patch_descs = torch.cat(patch_descs, dim=0) # [N, n_p, d_dim]
        return patch_descs
    
    # Get the database descriptors
    num_db = vpr_ds.database_num # 数据集中database的数量，约定：数据集里 前 num_db 个样本 属于库
    ds_len = len(vpr_ds) # 整个数据集长度 = 库图像数 + 查询图像数
    # 要求 ds_len 严格大于 num_db，否则缺少查询
    assert ds_len > num_db, "Either no queries or length mismatch"
    
    # 2. 获取VLAD的聚类中心，要么从已有缓存中恢复，要么在database 子集 上现提 patch 特征再 fit
    if vlad.can_use_cache_vlad():
        # VLAD 内部判断：聚类中心等相关状态已经有一份有效磁盘缓存
        if verbose:
            print("Valid cache found, using it")
        
        # 不传描述子矩阵，表示 不重新跑 KMeans，只从缓存加载
        vlad.fit(None)  # Nothing to fit (restore cache)
    else:
        # 没有缓存
        # Get cluster centers in the VLAD
        if verbose:
            print("Building VLAD cluster centers...")
        # 从 0 .. num_db-1 按步长 sub_sample_db_vlad 取样
        db_indices = np.arange(0, num_db, largs.sub_sample_db_vlad)
        # 每张图生成一个patch序列 [N, n_patches, d_dim] N为子采样后的数量
        full_db_vlad = extract_patch_descriptors(db_indices)
        # 把中间张量存盘
        # torch.save(full_db_vlad,"full_db_vlad_dinov2_128.pt")
        if verbose:
            print(f"Database (for VLAD) shape: {full_db_vlad.shape}")

        # 取出单描述子维度 d_dim
        d_dim = full_db_vlad.shape[2]
        if verbose:
            print(f"Descriptor dimensionality: {d_dim}")
        
        # ein.rearrange(..., "n k d -> (n k) d")：把 [N, n_p, d] 展成 [N×n_p, d]
        # vlad.fit 做聚类
        vlad.fit(ein.rearrange(full_db_vlad, "n k d -> (n k) d"))
        # 删除大张量
        del full_db_vlad

    # VLAD cluster centers loaded
    if verbose:
        print(f"VLAD cluster centers shape: "\
                f"{vlad.c_centers.shape}, ({vlad.c_centers.dtype})")
    
    # 3. Get VLADs of the database 为 database 构建 VLAD
    if verbose:
        print("Building VLADs for database...")
    db_indices = np.arange(0, num_db, largs.sub_sample_db)
    # 根据这些索引拿到每张图对应的相对路径字符串，用作 缓存键
    db_img_names = vpr_ds.get_image_relpaths(db_indices)
    if vlad.can_use_cache_ids(db_img_names):
        # 若 vlad.can_use_cache_ids(db_img_names) 为真，说明这些图对应的 VLAD 已在磁盘缓存里
        if verbose:
            print("Valid cache found, using it")
        # generate_multi 第一个参数传 [None] * len(db_indices)，表示不再传入 patch 特征，只按 db_img_names 读缓存得到 db_vlads
        db_vlads = vlad.generate_multi([None] * len(db_indices), 
                db_img_names)
    else:
        # 需要重新算VLAD
        if verbose:
            print("Valid cache not found, doing forward pass")
        # All database descs (local descriptors): [n_db, n_d, d_dim]
        full_db = extract_patch_descriptors(db_indices)
        if verbose:
            print(f"Full database descriptor shape: {full_db.shape}")
        # 用 patch 描述子算每条图的 VLAD，并按名写入/更新缓存
        db_vlads: torch.Tensor = vlad.generate_multi(full_db, 
                db_img_names)
        del full_db
    if verbose:
        print(f"Database VLADs shape: {db_vlads.shape}")
    
    # 4. Get VLADs of the queries 为 queries 构建 VLAD
    if verbose:
        print("Building VLADs for queries...")
    qu_indices = np.arange(num_db, ds_len, largs.sub_sample_qu)
    qu_img_names = vpr_ds.get_image_relpaths(qu_indices)
    if vlad.can_use_cache_ids(qu_img_names):
        if verbose:
            print("Valid cache found, using it")
        qu_vlads = vlad.generate_multi([None] * len(qu_indices), 
                qu_img_names)
    else:
        if verbose:
            print("Valid cache not found, doing forward pass")
        full_qu = []
        # Get global descriptors for queries
        full_qu = extract_patch_descriptors(qu_indices)
        if verbose:
            print(f"Full query descriptor shape: {full_qu.shape}")
        qu_vlads: torch.Tensor = vlad.generate_multi(full_qu,
                qu_img_names)
        del full_qu
    if verbose:
        print(f"Query VLADs shape: {qu_vlads.shape}")
    
    # 5. Append to db_vlads for vpair distractors 为干扰库构建 VLAD
    if vpr_distractor_ds is not None:
        num_dis_db = vpr_distractor_ds.database_num
        if verbose:
            print("Extending VLADs for vpair distractors...")
        try:
            db_dis_indices = np.arange(0, num_dis_db, largs.sub_sample_db)
            db_dis_img_names = vpr_distractor_ds.get_image_relpaths(db_dis_indices)
            if vlad.can_use_cache_ids(db_dis_img_names):
                if verbose:
                    print("Valid cache found, using it")
                db_dis_vlads = vlad.generate_multi([None] * len(db_dis_indices), 
                        db_dis_img_names)
            else:
                if verbose:
                    print("Valid cache not found, doing forward pass")
                # All database descs (local descriptors): [n_db, n_d, d_dim]
                full_dis_db = extract_patch_descriptors(db_dis_indices, 
                        use_distractor=True)
                if verbose:
                    print(f"Full distractor database descriptor shape: {full_dis_db.shape}")
                db_dis_vlads: torch.Tensor = vlad.generate_multi(full_dis_db, 
                        db_dis_img_names)
                del full_dis_db
            if verbose:
                print(f"Distractor Database VLADs shape: {db_dis_vlads.shape}")
            combined_db_vlads = torch.concatenate((db_vlads,db_dis_vlads),0)
            db_vlads = combined_db_vlads
            if verbose:
                # db_vlads = db_vlads + db_dis_vlads
                print(f"Combined Database VLADs shape: {db_vlads.shape}")
        except RuntimeError as exc:
            print(f"Runtime error: {exc}")
            traceback.print_exc()
            print("Ignoring vpair distractors")
    
    # Return VLADs
    return db_vlads, qu_vlads


@torch.no_grad() # 整个函数有 @torch.no_grad()，说明推理/评估阶段不记录梯度，省显存更快·
def main(largs: LocalArgs):
    print(f"Arguments: {largs}")
    seed_everything(42) # 固定随机种子
    
    # WandB（Weights & Biases）是一个机器学习实验管理平台，核心作用是把训练/评估过程系统化记录下来，方便比较和复现
    # 如果不开启 use_wandb，脚本也能跑，只是不会上传到 WandB
    # if largs.prog.use_wandb:
    #     # Launch WandB
    #     # wandb.init(...)：在指定 项目 / 团队或用户（entity） 下创建一次 run，后续 wandb.log(...) 都记在这次 run 里
    #     wandb_run = wandb.init(project=largs.prog.wandb_proj, 
    #             entity=largs.prog.wandb_entity, config=largs,
    #             group=largs.prog.wandb_group, 
    #             name=largs.prog.wandb_run_name)
    #     print(f"Initialized WandB run: {wandb_run.name}")
    
    print("--------- Generating VLADs ---------")
    ds_dir = largs.prog.data_vg_dir # 数据集根目录
    ds_name = largs.prog.vg_dataset_name # 数据集标识名
    print(f"Dataset directory: {ds_dir}")
    print(f"Dataset name: {ds_name}, split: {largs.data_split}")
    # Load dataset 选用哪个数据集构建 vpr_ds 对象
    if ds_name=="baidu_datasets":
        vpr_ds = Baidu_Dataset(largs.bd_args, ds_dir, ds_name, 
                            largs.data_split)
    elif ds_name=="Oxford":
        vpr_ds = Oxford(ds_dir)
    elif ds_name=="Oxford_25m":
        vpr_ds = Oxford(ds_dir, override_dist=25)
    elif ds_name=="gardens":
        vpr_ds = Gardens(largs.bd_args,ds_dir,ds_name,largs.data_split)
    elif ds_name.startswith("Tartan_GNSS"):
        vpr_ds = Aerial(largs.bd_args,ds_dir,ds_name,largs.data_split)
    elif ds_name.startswith("hawkins"): # Use only long_corridor
        vpr_ds = Hawkins(largs.bd_args,ds_dir,"hawkins_long_corridor",largs.data_split)
    elif ds_name=="VPAir":
        vpr_ds = VPAir(largs.bd_args,ds_dir,ds_name,largs.data_split)
        vpr_distractor_ds = VPAir_Distractor(largs.bd_args,ds_dir,ds_name,largs.data_split)
    elif ds_name=="laurel_caverns":
        vpr_ds = Laurel(largs.bd_args,ds_dir,ds_name,largs.data_split)
    elif ds_name=="eiffel":
        vpr_ds = Eiffel(largs.bd_args,ds_dir,ds_name,largs.data_split)
    else:
        vpr_ds = BaseDataset(largs.bd_args, ds_dir, ds_name, 
                        largs.data_split)
    
    # 在数据集加载完后，调用 build_vlads 得到数据库与VLAD向量，并从中推出描述子维度和VLAD 向量总维度
    if ds_name=="VPAir":
        # vpr_distractor_ds（干扰库）
        db_vlads, qu_vlads = build_vlads(largs, vpr_ds,vpr_distractor_ds=vpr_distractor_ds)
    else:
        db_vlads, qu_vlads = build_vlads(largs, vpr_ds)
    print("--------- Generated VLADs ---------")
    # VLAD 通常是 每个聚类中心一段长度为 d 的残差，拼起来总长是 num_clusters × d
    desc_dim = db_vlads.shape[1]//largs.num_clusters
    vlad_dim = db_vlads.shape[1]
    
    # 启用PCA时: 高维 VLAD → 低维实值向量 → 行 L2 归一化 → 再算 Recall
    # 在 pca_dim_reduce 不为 None 时，对已经算好的 db_vlads / qu_vlads 做 PCA 降维
    # 并把结果重新变成 L2 归一化后的 PyTorch 张量，供后面的 get_top_k_recal 使用
    if largs.pca_dim_reduce is not None:
        # 输入是 NumPy 数组 x，形状大致 [N, n_down],对每一行做 L2 归一化：x / ||x||
        # 再转成张量，放到与原来 db_vlads 相同的 device，并 contiguous() 保证内存布局连续
        # 目的：降维后向量尺度会变，归一化后更适合用余弦相似度类检索（具体取决于 get_top_k_recall 里怎么算距离）
        norm_descs = lambda x: torch.from_numpy(x/np.linalg.norm(x, 
            axis=-1, keepdims=True)).to(db_vlads.device).contiguous()

        print("----- Reducing VLADs with PCA -----")
        n_original, n_down = db_vlads.shape[1], largs.pca_dim_reduce
        print(f"Reducing from {n_original} to {n_down} dimensions")
        # 把 db_vlads、qu_vlads 先 .cpu().numpy()，在 CPU 上做 PCA
        # n_down 是目标维度；whitening 由 largs.pca_whitening 控制（是否白化）
        down_db_vlads, down_qu_vlads = reduce_pca(
                db_vlads.cpu().numpy(), qu_vlads.cpu().numpy(), 
                n_down, whitening=largs.pca_whitening)
        # 更新 VLAD 维度
        vlad_dim = n_down
        # Technically, they aren't VLADs now, but compatibility :) 行归一化
        db_vlads = norm_descs(down_db_vlads)
        qu_vlads = norm_descs(down_qu_vlads)
    
    print("----- Calculating recalls through top-k matching -----")
    # 用数据库向量 db_vlads 检索查询向量 qu_vlads 并按数据集给的 真值正样本 计算 Recall@K
    dists, indices, recalls = get_top_k_recall(largs.top_k_vals, 
        db_vlads, qu_vlads, vpr_ds.soft_positives_per_query, 
        sub_sample_db=largs.sub_sample_db, 
        sub_sample_qu=largs.sub_sample_qu)
    print("------------ Recalls calculated ------------")
    _query_retrieval_report(largs, vpr_ds, dists, indices)
    
    print("--------------------- Results ---------------------")
    # 在评估跑完后，整理一份可打印、可上传 WandB、可落盘的结果元数据字典 results
    ts = time.strftime(f"%Y_%m_%d_%H_%M_%S")
    # 结果缓存目录
    caching_directory = largs.prog.cache_dir
    results = {
        "Model-Type": str(largs.model_type),
        "Desc-Layer": str(largs.desc_layer), # dino 哪一层抽取
        "Desc-Facet": str(largs.desc_facet), # 哪一路 attention 抽取
        "Desc-Dim": str(desc_dim), # 每个聚类对应的局部维度（由 vlad_dim // num_clusters 推出）
        "VLAD-Dim": str(vlad_dim), # 最终全局向量长度（PCA 后会被改成降维后的维度）
        "Num-Clusters": str(largs.num_clusters), # VLAD 聚类中心数
        "Experiment-ID": str(largs.exp_id),
        "DB-Name": str(ds_name),
        "Num-DB": str(len(db_vlads)), # 实际参与的检索条数
        "Num-QU": str(len(qu_vlads)), # 实际参与的检索条数
        "Agg-Method": "VLAD",
        "Timestamp": str(ts)
    }
    print("Results: ")
    # 先遍历results字典，打印每个键值对
    for k in results:
        print(f"- {k}: {results[k]}")
    print("- Recalls: ")
    # 再遍历 recals 
    for k in recalls:
        results[f"R@{k}"] = recalls[k]
        print(f"  - R@{k}: {recalls[k]:.5f}")

    # 横轴是 K，纵轴是对应 recall
    if largs.show_plot:
        plt.plot(recalls.keys(), recalls.values())
        plt.ylim(0, 1)
        plt.xticks(largs.top_k_vals)
        plt.xlabel("top-k values")
        plt.ylabel(r"% recall")
        plt_title = "Recall curve"
        if largs.exp_id is not None:
            plt_title = f"{plt_title} - Exp {largs.exp_id}"
        if largs.prog.use_wandb:
            plt_title = f"{plt_title} - {wandb_run.name}"
        plt.title(plt_title)
        plt.show()
    
    # Log to WandB
    # 把结果交给 WandB、把检索明细塞进 results、按 exp_id 决定是否用 joblib 落盘，最后结束 WandB 并打印结束标记
    # if largs.prog.use_wandb:
    #     wandb.log(results)
    #     for tk in recalls:
    #         wandb.log({"Recall-All": recalls[tk]}, step=int(tk))
    
    # Add retrievals
    results["Qual-Dists"] = dists
    results["Qual-Indices"] = indices
    save_res_file = None
    if largs.exp_id == True:
        save_res_file = caching_directory
    elif type(largs.exp_id) == str:
        save_res_file = f"{caching_directory}/experiments/"\
                        f"{largs.exp_id}"
    if save_res_file is not None:
        if not os.path.isdir(save_res_file):
            os.makedirs(save_res_file)
        save_res_file = f"{save_res_file}/results_{ts}.gz"
        print(f"Saving result in: {save_res_file}")
        joblib.dump(results, save_res_file)
    else:
        print("Not saving results")
    
    # if largs.prog.use_wandb:
    #     wandb.finish()
    print("--------------------- END ---------------------")


# %%
if __name__ == "__main__" and ("ipykernel" not in sys.argv[0]):
    largs = tyro.cli(LocalArgs, description=__doc__)
    _start = time.time()
    try:
        main(largs)
    except:
        print("Unhandled exception")
        traceback.print_exc()
    finally:
        print(f"Program ended in {time.time()-_start:.3f} seconds")
        exit(0)


# %%

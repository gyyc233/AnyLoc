# Knowin room：文件夹数据库 + 文件夹查询，DINOv2 + VLAD 检索与拼图
"""
    - 数据库：`{knowin_root}/{db_dir_name}` 下所有常见图像格式；
    - 查询：`{knowin_root}/{query_dir_name}` 下同上；
    - VLAD 聚类中心仅在数据库图像的 patch 描述子上拟合；再为库 / 查询算 VLAD，FAISS 检索，
      并为每张查询图保存「查询 | Top-K 库图」拼图。

    默认 ``knowin_root`` 为仓库下 ``data/knowin_room``（即 ``data/knowin_room/data_base`` 与 ``.../query``）。
"""

# %%
import os
import sys
from pathlib import Path

dir_name = None
try:
    dir_name = os.path.dirname(os.path.realpath(__file__))
except NameError:
    dir_name = os.path.abspath("")
lib_path = os.path.realpath(f"{Path(dir_name).parent}")
if lib_path not in sys.path:
    print(f"Adding library path: {lib_path} to PYTHONPATH")
    sys.path.append(lib_path)
else:
    print(f"Library path {lib_path} already in PYTHONPATH")

# %%
import torch
from torch.nn import functional as F
from torchvision import transforms as T
from PIL import Image
import numpy as np
import tyro
from dataclasses import dataclass
from typing import List, Literal, Optional, Tuple, Union
import faiss
import einops as ein
import matplotlib.pyplot as plt
import time
import traceback
from tqdm.auto import tqdm
from natsort import natsorted

from utilities import VLAD, seed_everything, reduce_pca
from utilities import DinoV2ExtractFeatures
from configs import ProgArgs, BaseDatasetArgs, base_dataset_args, device
from dvgl_benchmark.datasets_ws import base_transform


_IMG_SUFFIX = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")


def _list_images(folder: str) -> List[str]:
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Not a directory: {folder}")
    out: List[str] = []
    for root, _, files in os.walk(folder):
        for f in files:
            if f.lower().endswith(_IMG_SUFFIX):
                out.append(os.path.join(root, f))
    return natsorted(out)


def _cache_key(path: str) -> str:
    return os.path.normpath(os.path.abspath(os.path.realpath(path)))


def image_path_to_tensor(path: str, resize_hw: List[int]) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    t = base_transform(img)
    return T.functional.resize(t, list(resize_hw))


@dataclass
class KnowinArgs:
    """Knowin 房间数据：双文件夹 VPR（无 GPS / 无 BaseDataset）。"""
    prog: ProgArgs = ProgArgs()
    bd_args: BaseDatasetArgs = base_dataset_args
    # 数据集根目录（其下有 db_dir_name 与 query_dir_name）
    knowin_root: Path = Path(__file__).resolve().parent.parent / "data" / "knowin_room"
    db_dir_name: str = "data_base"
    query_dir_name: str = "query"

    model_type: Literal[
        "dinov2_vits14", "dinov2_vitb14", "dinov2_vitl14", "dinov2_vitg14"
    ] = "dinov2_vits14"
    num_clusters: int = 8
    desc_layer: int = 11
    desc_facet: Literal["query", "key", "value", "token"] = "key"
    vlad_assignment: Literal["hard", "soft"] = "hard"
    vlad_soft_temp: float = 1.0
    cache_vlad_descs: bool = True

    sub_sample_db_vlad: int = 1
    sub_sample_db: int = 1

    pca_dim_reduce: Union[int, None] = None
    pca_whitening: bool = True

    retrieval_k: int = 20
    viz_topk: int = 5
    # 拼图输出目录；默认 {prog.cache_dir}/knowin_room_retrieval_viz
    output_viz_dir: Optional[Path] = None


def faiss_retrieval_topk(
    db: torch.Tensor,
    qu: torch.Tensor,
    k: int,
    method: str = "cosine",
    norm_descs: bool = True,
    use_gpu: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    if k < 1:
        raise ValueError("retrieval_k must be >= 1")
    if len(qu.shape) == 1:
        qu = qu.unsqueeze(0)
    if norm_descs:
        db = F.normalize(db)
        qu = F.normalize(qu)
    d_dim = db.shape[1]
    if method == "cosine":
        index = faiss.IndexFlatIP(d_dim)
    elif method == "l2":
        index = faiss.IndexFlatL2(d_dim)
    else:
        raise NotImplementedError(f"Method: {method}")
    if use_gpu:
        res = faiss.StandardGpuResources()
        index = faiss.index_cpu_to_gpu(res, 0, index)
    index.add(db)
    distances, indices = index.search(qu, k)
    return distances, indices


@torch.no_grad()
def _extract_patch_tensors(
    dino: DinoV2ExtractFeatures,
    paths: List[str],
    resize_hw: List[int],
    device_: torch.device,
    verbose: bool,
) -> torch.Tensor:
    patch_descs: List[torch.Tensor] = []
    for p in tqdm(paths, disable=not verbose):
        img = image_path_to_tensor(p, resize_hw).to(device_)
        c, h, w = img.shape
        h_new, w_new = (h // 14) * 14, (w // 14) * 14
        img_in = T.CenterCrop((h_new, w_new))(img)[None, ...]
        ret = dino(img_in)
        patch_descs.append(ret.cpu())
    return torch.cat(patch_descs, dim=0)


@torch.no_grad()
def run_knowin(args: KnowinArgs, verbose: bool = True) -> None:
    root = os.path.realpath(os.path.expanduser(str(args.knowin_root)))
    db_root = os.path.join(root, args.db_dir_name)
    qu_root = os.path.join(root, args.query_dir_name)
    db_paths = _list_images(db_root)
    qu_paths = _list_images(qu_root)
    if len(db_paths) == 0:
        raise RuntimeError(f"No images under database folder: {db_root}")
    if len(qu_paths) == 0:
        raise RuntimeError(f"No images under query folder: {qu_root}")

    cache_root = os.path.realpath(os.path.expanduser(str(args.prog.cache_dir)))
    cache_dir = None
    if args.cache_vlad_descs:
        cache_dir = (
            f"{cache_root}/vlad_descs/Dino/knowin_room/"
            f"{args.model_type}-{args.desc_facet}-"
            f"L{args.desc_layer}-C{args.num_clusters}"
        )
        os.makedirs(cache_dir, exist_ok=True)
        if verbose:
            print(f"VLAD cache: {cache_dir}")

    db_keys = [_cache_key(p) for p in db_paths]
    qu_keys = [_cache_key(p) for p in qu_paths]

    vlad = VLAD(
        args.num_clusters,
        None,
        vlad_mode=args.vlad_assignment,
        soft_temp=args.vlad_soft_temp,
        cache_dir=cache_dir,
    )
    dino = DinoV2ExtractFeatures(
        args.model_type, args.desc_layer, args.desc_facet, device=device
    )
    if verbose:
        print("Dino model loaded")

    resize = list(args.bd_args.resize)
    db_indices_fit = np.arange(0, len(db_paths), args.sub_sample_db_vlad)
    db_indices_vlad = np.arange(0, len(db_paths), args.sub_sample_db)
    fit_paths = [db_paths[i] for i in db_indices_fit]
    vlad_db_paths = [db_paths[i] for i in db_indices_vlad]
    vlad_db_keys = [db_keys[i] for i in db_indices_vlad]

    if vlad.can_use_cache_vlad():
        if verbose:
            print("Loading VLAD cluster centers from cache")
        vlad.fit(None)
    else:
        if verbose:
            print("Fitting VLAD cluster centers on database patches...")
        descs_fit = _extract_patch_tensors(
            dino, fit_paths, resize, device, verbose
        )
        vlad.fit(ein.rearrange(descs_fit, "n k d -> (n k) d"))
        del descs_fit

    if verbose:
        print(f"VLAD cluster centers: {vlad.c_centers.shape}")

    if verbose:
        print("Database VLADs...")
    if vlad.can_use_cache_ids(vlad_db_keys):
        db_vlads = vlad.generate_multi([None] * len(vlad_db_paths), vlad_db_keys)
    else:
        full_db = _extract_patch_tensors(
            dino, vlad_db_paths, resize, device, verbose
        )
        db_vlads = vlad.generate_multi(full_db, vlad_db_keys)
        del full_db

    if verbose:
        print("Query VLADs...")
    if vlad.can_use_cache_ids(qu_keys):
        qu_vlads = vlad.generate_multi([None] * len(qu_paths), qu_keys)
    else:
        full_qu = _extract_patch_tensors(dino, qu_paths, resize, device, verbose)
        qu_vlads = vlad.generate_multi(full_qu, qu_keys)
        del full_qu

    if verbose:
        print(f"db_vlads {db_vlads.shape}, qu_vlads {qu_vlads.shape}")

    if args.pca_dim_reduce is not None:
        norm_descs = lambda x: torch.from_numpy(
            x / np.linalg.norm(x, axis=-1, keepdims=True)
        ).to(db_vlads.device).contiguous()
        if verbose:
            print(
                f"PCA: {db_vlads.shape[1]} -> {args.pca_dim_reduce} "
                f"(whitening={args.pca_whitening})"
            )
        down_db, down_qu = reduce_pca(
            db_vlads.cpu().numpy(),
            qu_vlads.cpu().numpy(),
            args.pca_dim_reduce,
            whitening=args.pca_whitening,
        )
        db_vlads = norm_descs(down_db)
        qu_vlads = norm_descs(down_qu)

    k = min(args.retrieval_k, len(db_vlads))
    if verbose:
        print(f"FAISS Top-{k} (cosine IP)")
    dists, indices = faiss_retrieval_topk(
        db_vlads, qu_vlads, k, method="cosine", norm_descs=True, use_gpu=False
    )

    k_show = max(1, min(args.viz_topk, k))
    viz_dir = args.output_viz_dir
    if viz_dir is None:
        viz_dir = Path(cache_root) / "knowin_room_retrieval_viz"
    else:
        viz_dir = Path(os.path.realpath(os.path.expanduser(str(viz_dir))))
    viz_dir.mkdir(parents=True, exist_ok=True)

    if verbose:
        print(f"Saving collages ({k_show} neighbors) to: {viz_dir}")

    for qi, q_path in enumerate(qu_paths):
        if verbose:
            print(f"\n--- Query [{qi}] {q_path} ---")
        for rank in range(k_show):
            db_row = int(indices[qi, rank])
            full_db_idx = int(db_indices_vlad[db_row])
            sim = float(dists[qi, rank])
            if verbose:
                print(
                    f"  Rank {rank + 1}: db idx {full_db_idx} "
                    f"({vlad_db_paths[db_row]})  sim={sim:.4f}"
                )
        fig, axes = plt.subplots(1, 1 + k_show, figsize=(3.6 * (1 + k_show), 3.8))
        axes[0].imshow(Image.open(q_path).convert("RGB"))
        axes[0].set_title(f"Q {qi}\n{os.path.basename(q_path)}", fontsize=8)
        axes[0].axis("off")
        for rank in range(k_show):
            db_row = int(indices[qi, rank])
            db_path = vlad_db_paths[db_row]
            ax = axes[rank + 1]
            ax.imshow(Image.open(db_path).convert("RGB"))
            ax.set_title(f"#{rank + 1}\n{dists[qi, rank]:.3f}", fontsize=8)
            ax.axis("off")
            for spine in ax.spines.values():
                spine.set_edgecolor("steelblue")
                spine.set_linewidth(2)
        fig.tight_layout()
        safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in os.path.basename(q_path))
        out_p = viz_dir / f"query_{qi:04d}_{safe}_top{k_show}.png"
        fig.savefig(out_p, dpi=150, bbox_inches="tight")
        plt.close(fig)
        if verbose:
            print(f"  saved: {out_p}")


def main():
    seed_everything(42)
    args = tyro.cli(KnowinArgs, description=__doc__)
    run_knowin(args, verbose=True)


if __name__ == "__main__" and ("ipykernel" not in sys.argv[0]):
    _start = time.time()
    try:
        main()
    except Exception:
        print("Unhandled exception")
        traceback.print_exc()
    finally:
        print(f"Program ended in {time.time() - _start:.3f} seconds")
        sys.exit(0)

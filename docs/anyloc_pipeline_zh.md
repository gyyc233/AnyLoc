# AnyLoc 主步骤与对应代码位置

本文档描述论文核心方法 **AnyLoc-VLAD-DINOv2** 在本仓库中的实现落点：DINOv2 提取 patch 级描述子，VLAD 聚合成全局向量；评测脚本可选 PCA 与 top-k 检索。

## 核心实现文件


| 组件              | 文件                                                                     | 说明                                                                                                                                             |
| --------------- | ---------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| DINOv2 patch 特征 | [utilities.py](../utilities.py) 中 `DinoV2ExtractFeatures`（约 219–288 行） | `torch.hub.load('facebookresearch/dinov2', ...)`，对指定 `layer` 的 `token` 或 `qkv` 分支注册 hook，`__call__` 返回 `[B, num_patches, dim]`（实现见约 263–285 行） |
|                 | 同文件 `VLAD`（约 624 行起）                                                   | `fit` 建立/加载聚类中心；`generate` / `generate_multi` 生成全局向量；残差在 `generate_res_vec`                                                                    |
| 检索与 Recall      | 同文件 `get_top_k_recall`（约 390 行起）                                       | Faiss 索引 + 与 `gt_pos` 对比算 top-k recall                                                                                                         |
| PCA（可选）         | 同文件 `reduce_pca`（约 522 行起）                                             | 脚本里对 VLAD 向量降维时用                                                                                                                               |


[demo/](../demo/) 目录为自包含 quick start：从 `demo/` 运行时 import 的是 [demo/utilities.py](../demo/utilities.py) 中与根目录同名的类（逻辑对齐）。

---

## 主步骤（按执行顺序）

### 1. 资源与数据准备

- **下载 VLAD 词表缓存（聚类中心等）**  
  - Demo：[demo/anyloc_vlad_generate.py](../demo/anyloc_vlad_generate.py) 中 `download_cache()`（约 69–78 行），使用 `od_down_links["cache"]`。示例数据：`download_test_data()`（约 83–99 行）。  
  - 评测：数据集路径与 `cache_dir` 在 [configs.py](../configs.py) 的 `ProgArgs`（`data_vg_dir`、`cache_dir` 等）。
- **加载 VPR 数据集（评测脚本）**  
  - [scripts/dino_v2_vlad.py](../scripts/dino_v2_vlad.py) 的 `main()` 中（约 324–347 行）按 `vg_dataset_name` 选择 `BaseDataset` 或 [custom_datasets/](../custom_datasets/) 下的各 `*_Dataset`。

### 2. 构建特征提取器（DINOv2）

- **实例化**  
  - Demo：`main()` 中 `DinoV2ExtractFeatures("dinov2_vitg14", desc_layer, desc_facet, device=...)`（约 139–140 行）。  
  - 评测：`build_vlads()` 内（约 159–160 行）。

### 3. 图像预处理

- **ToTensor + ImageNet 归一化；按最长边缩放；裁剪为 patch 尺寸 14 的倍数**  
  - Demo：`main()` 中 `tvf.Compose` 与 `T.resize` / `CenterCrop`（约 144–203 行）。  
  - 评测：`build_vlads` 内嵌套函数 `extract_patch_descriptors`（约 164–188 行）。

### 4. 提取 patch 描述子

- **前向 + hook 取中间层 Q/K/V 或 token**  
  - `DinoV2ExtractFeatures.__call_`_（[utilities.py](../utilities.py) 约 263–285 行）。  
  - Demo 中调用：`extractor(img_pt)`（约 207 行）。

### 5. VLAD 词表（聚类中心）

- **从缓存加载**（demo 与发布词表）  
  - Demo：拼接 `c_centers_file` 路径、`VLAD(..., cache_dir=...)` + `vlad.fit(None)`（约 152–165 行）。
- **在数据库上现算 KMeans**（评测脚本无有效 cache 时）  
  - `build_vlads`：`extract_patch_descriptors` → `ein.rearrange` 展平 → `vlad.fit(...)`（约 200–212 行）。
- **离线构建全局词表**（开发/论文用）  
  - 例如 [scripts/dino_v2_vlad_global_vocab.py](../scripts/dino_v2_vlad_global_vocab.py)（`build_vlads` 变体）。

### 6. 聚合为全局 VLAD 向量

- **单图**  
  - Demo：`vlad.generate(ret.cpu().squeeze())`（约 213 行）；`np.save` 写 `.npy`（约 218–219 行）。
- **数据库/查询批量**  
  - 评测：`vlad.generate_multi(full_db, db_img_names)` / `generate_multi(full_qu, ...)`（约 236–261 行；VPAir distractor 见约 266–293 行）。
- **内部**  
  - `VLAD.generate` → `generate_res_vec`；硬/软分配在 `generate` 内（utilities.py 约 819–890 行）。

### 7. （可选）PCA 降维

- **评测脚本**  
  - `main()` 中 `reduce_pca` + L2 归一化（[scripts/dino_v2_vlad.py](../scripts/dino_v2_vlad.py) 约 357–369 行）。

### 8. 检索与指标

- **top-k 匹配与 Recall**  
  - `get_top_k_recall(...)`（`main()` 约 371–375 行）。

---

## 流程图（核心方法）

```mermaid
flowchart LR
  subgraph prep [Data_and_cache]
    DS[datasets_or_images]
    CC[c_centers_cache]
  end
  subgraph feat [DINOv2]
    D[DinoV2ExtractFeatures]
  end
  subgraph vlad [VLAD]
    F[fit]
    G[generate_or_generate_multi]
  end
  subgraph eval [Eval_optional]
    P[reduce_pca]
    R[get_top_k_recall]
  end
  DS --> D
  CC --> F
  D --> G
  F --> G
  G --> P
  P --> R
  G --> R
```



---

## 入口脚本速查


| 目的                          | 入口                                                                               |
| --------------------------- | -------------------------------------------------------------------------------- |
| Quick start：生成全局 `.npy` 描述子 | [demo/anyloc_vlad_generate.py](../demo/anyloc_vlad_generate.py) 的 `main()`       |
| 完整基准：VLAD + recall + wandb  | [scripts/dino_v2_vlad.py](../scripts/dino_v2_vlad.py) 的 `main()`、`build_vlads()` |
| 聚类可视化（Gradio）               | [demo/gradio_imgs_vlad_clusters.py](../demo/gradio_imgs_vlad_clusters.py)        |


---

## 说明

- 仓库还包含 **DINOv1**（[dino_extractor.py](../dino_extractor.py)）、**CLIP**、**CosPlace**、**MixVPR** 等对比脚本（[scripts/](../scripts/) 下多种 `*_vlad.py` / `*_global_vpr.py`），结构类似但骨干与特征类不同；若只关心论文 SOTA 管线，以 **DinoV2ExtractFeatures + VLAD** 为主即可。  
- `_dinov2_tmp/` 为 DINOv2 源码副本；正常推理通过 `torch.hub` 加载，一般不必改该目录。

---

## 对照验证说明

本文档行号已对照当前仓库中的 [demo/anyloc_vlad_generate.py](../demo/anyloc_vlad_generate.py) 与 [scripts/dino_v2_vlad.py](../scripts/dino_v2_vlad.py) 核对；`utilities.py` 中类/函数起始行见上文「核心实现文件」表。
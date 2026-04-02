
## win11 run 

env: 

- gpu: NVIDIA GeForce RTX 5060 Laptop (8gb)
- 


```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"

pip install einops fast-pytorch-kmeans tyro natsort tqdm onedrivedownloader Pillow

pip install gradio matplotlib distinctipy scikit-learn joblib opencv-python

conda install -c pytorch faiss-gpu

pip install psutil

# --help 就是“自动把当前 dataclass 转成 CLI 帮助
python .\demo\anyloc_vlad_generate.py --help
```
## 数据集下载

win11 os `powershell` `Invoke-WebRequest -Uri "https://www.dropbox.com/scl/fi/dhyv4k932lxlbdygkolkf/AnyLoc2023-Public-Data.tar.gz?rlkey=8onlj7iezbiw0in1iul8breql&e=3&st=tjrn4vn9&dl=1" -OutFile "G:\VPR\AnyLoc2023-Public-Data.tar.gz"` 保存路径自己修改

解压
`tar -xzf "D:\ws\AnyLoc\data\AnyLoc2023-Public-Data.tar.gz" -C "D:\ws\AnyLoc\data"`

ubuntu os `wget "https://www.dropbox.com/scl/fi/dhyv4k932lxlbdygkolkf/AnyLoc2023-Public-Data.tar.gz?rlkey=8onlj7iezbiw0in1iul8breql&st=tjrn4vn9&dl=1" -O ./AnyLoc2023-Public-Data.tar.gz`

<!-- 只跑前10张做测试
`python demo/anyloc_vlad_generate.py --first-n 10 --out-dir "./data/CityCenter/GD_Images"`

用你自己的图片目录（关闭示例下载）
`python demo/anyloc_vlad_generate.py --use-example false --in-dir "D:/your/images" --out-dir "D:/your/gd_out"`

切换场景词表（aerial/indoor/urban）

`python demo/anyloc_vlad_generate.py --domain indoor --out-dir "./data/CityCenter/GD_Images"` -->

## run demo

可能需要的指令

```bash
pip install "huggingface_hub==0.25.2"
pip install -U "gradio==4.44.1" "gradio_client==1.3.0" "fastapi==0.112.2" "starlette==0.38.6" "pydantic==2.8.2"
```

1. python demo\anyloc_vlad_generate.py --no-use-example --in-dir .\cache\imgs\indoor --out-dir .\data\gd_indoor --domain indoor
2. python demo\gradio_imgs_vlad_clusters.py 
   1. 加载vlad词表
   2. 提取dino特征
   3. VLAD聚类
   4. 可视化

3. 生成VLAD `python .\scripts\dino_v2_vlad.py --prog.cache-dir D:\ws\AnyLoc\cache --prog.data-vg-dir D:\ws\AnyLoc\data --prog.vg-dataset-name 17places --exp-id 17_place_run1`
4. `python .\scripts\dino_v2_vlad.py --prog.cache-dir D:\ws\AnyLoc\cache --prog.data-vg-dir D:\ws\AnyLoc\data --prog.vg-dataset-name 17places --exp-id 17_place_run1 --query-eval-indices 30 --query-detail-topk 5 --save-query-viz`


`python .\scripts\dino_v2_vlad_only_retrieval.py --prog.cache-dir D:\ws\AnyLoc\cache --prog.data-vg-dir D:\ws\AnyLoc\data --prog.vg-dataset-name 17places --cache-vlad-descs --query-eval-indices 10 --query-detail-topk 5 --save-query-viz`

这条命令是在跑 dino_v2_vlad_only_retrieval.py：用 DINOv2 提局部特征 → 聚类做 VLAD → FAISS 做检索 → 对指定 query 打印 / 存拼图

- --prog.cache-dir D:\ws\AnyLoc\cache 工程缓存目录
- 开启 --cache-vlad-descs 时，VLAD 相关缓存会在其下
- --save-query-viz 会保存检索拼图
- --prog.data-vg-dir D:\ws\AnyLoc\data 数据集根目录
- --prog.vg-dataset-name 17places 对应 ProgArgs.vg_dataset_name：在 data_vg_dir 下用哪一套 VPR 数据集（这里是 17places）
- --cache-vlad-descs 对应 LocalArgs.cache_vlad_descs：是否启用 VLAD 磁盘缓存
  - 为真：会设置 vlad_descs/Dino/... 子目录，聚类中心 c_centers.pt、每张图的 _r.pt(残差) / _l.pt(hard模式保存)
- --query-eval-indices 10 对应 LocalArgs.query_eval_indices：在做检索结果展示时，要看第几条 query
- --query-detail-topk 5 对应 LocalArgs.query_detail_topk：对每个被选中的 query，在终端打印 / 拼图里展示检索结果的前几名

运行 knowin_room 进行检索

` python .\scripts\dino_v2_vlad_only_retrieval_knowin.py --prog.cache-dir D:\ws\AnyLoc\cache --knowin-root D:\ws\AnyLoc\data\knowin_room --retrieval-k 20 --viz-topk`

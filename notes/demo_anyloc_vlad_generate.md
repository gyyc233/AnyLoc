
## demo/anyloc_vlad_generate

domain

- LocalArgs.domain
- 含义：选择 VLAD 词表所属场景域（"aerial" | "indoor" | "urban"）。
- 作用：决定读取哪个聚类中心文件（路径里会带 .../domain/c_centers.pt）。
- 建议：尽量和你的数据场景一致（室内用 indoor，街景用 urban，航拍用 aerial），不匹配会掉点

num_c

- LocalArgs.num_c
- 含义：VLAD 聚类中心数量（cluster 数）。
- 作用：直接决定 VLAD 维度，近似为 num_c × descriptor_dim。
- 影响：
- 更大：表达能力更强，可能更准，但更慢、更占内存。
- 更小：更快更省，但可能损失区分度。
- 注意：必须和缓存里的 c_centers.pt 一致，脚本里有断言检查

desc_layer

- main() 里固定写了 desc_layer = 31
- 含义：从 DINOv2 的第几层取中间特征
- 作用：不同层语义粒度不同（浅层偏纹理，深层偏语义）
- 影响：会显著影响检索效果，通常需要结合数据集做实验调参

desc_facet

- desc_facet = "value"
- 含义：从 attention 的哪一路取特征：query/key/value/token
- 作用：决定特征来源（Q/K/V 或 block 输出 token）
- 影响：不同 facet 的判别性会不同；AnyLoc 常见配置之一是 value

max_img_size

- LocalArgs.max_img_size 输入图像最长边上限，超过就按比例缩小
- 脚本后面还会把尺寸裁到 14 的倍数，以适配 ViT patch




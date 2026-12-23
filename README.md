# LLRR 与 LLRR-PWC 复现

独立 PyTorch 实现，对应 Shen、Liu、Chang 的论文。包含传统 LRR、LLRR、LLRR-PWC、固定阈值 LLRR-0.05、LISTA 对照、带参数空间约束的 PWC 变体，以及模拟、误差界、聚类和深度消融入口。 [论文 DOI](https://doi.org/10.1016/j.neunet.2025.107798)

## 安装

使用 64 位 Python 3.11。解压后在本目录打开 PowerShell。先选择一种 PyTorch 安装方式，再安装其余依赖。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\Activate.ps1
```

如需复用验证用的完整 Windows 依赖版本，安装 PyTorch 后用 `requirements-lock-windows.txt` 替换 `requirements.txt`。

CUDA 11.8 版将上面安装 PyTorch 的一行替换为以下命令。训练时添加 `--device cuda`。交付验证使用 Windows、Python 3.11 和 CPU。CUDA 版本提供安装命令，未在本次运行中验证。

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu118
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Linux / macOS 可用 `python3.11 -m venv .venv` 和 `source .venv/bin/activate` 后运行对应的 `python -m pip` 命令。macOS 可从 PyPI 安装 `torch==2.5.1`。PowerShell 如禁止执行激活脚本，可直接把下面命令中的 `python` 改成 `.\.venv\Scripts\python.exe`。 [PyTorch 2.5.1 安装说明](https://pytorch.org/get-started/previous-versions/#v251)

## 快速验证

```powershell
python run.py simulate --demo --theorem --methods llrr pwc pwc-constrained llrr-fixed lista --out runs/sim-smoke
python run.py cluster --demo --tsne --depth-sweep 3 --out runs/cluster-smoke
```

两个 demo 都使用固定种子的合成数据。默认使用 float64。GPU 可传 `--device cuda`，也可用 `--dtype float32` 改变精度。

## 第 5.1 节，模拟恢复与收敛曲线

```powershell
python run.py simulate --theorem --out runs/simulation
```

默认取 m=384、p=40、秩 8、训练 8000 个样本、测试 1000 个样本、batch 40、10 层、噪声方差 0/0.1/0.2，按照论文第 5.1 节构造观测。固定同一个字典和测试集，跨方差共享标准化噪声抽样。论文未明确指定每个样本矩阵的列数、P/Q 采样尺度和完整训练流程。这里使用 40 列、标准高斯因子相乘后除以 √rank、Adam 学习率 0.001 和 10 epoch，可通过参数覆盖。训练缓存使用数 GB 内存，可先用 `--epochs 1` 验证完整形状。

- 图 2 对应无噪声 LLRR 的阈值和耦合残差 `||I-W1-W2 A||F`。
- 图 3 按式 (29) 对整个测试集求误差平方和与真值平方和的比，输出其 `log10`。这与把 dB 定义为 `10 log10` 的作图口径相差 10 倍。运行保留实际结果，论文描述的极低误差没有作为拟合目标。
- 图 4 比较多组 λ 的传统 LRR 和学习到的 PWC，传统 LRR 用谱范数设置步长。Algorithm 1 的循环条件按常规解释为变化量不超过容差即停止。
- `--theorem` 额外构造满足式 (20) 的解析 W，并用附录 F 的递推计算阈值与误差上界。有限测试集只用于确定该集合的 Bop 和噪声核范数上界 ε。代码分别报告实测误差和上界。这个检查与学习版网络的结果各自保存。
- `pwc` 采用式 (18) 的耦合结构，直接学习 W。`pwc-constrained` 把奇异向量基上的活跃对角元素限制在 [1−ν,1] 并令非对角元素为零。训练得到的阈值和解析上界里的阈值计划属于不同的实验。参数统计按实际可训练张量计数。

## 第 5.2 节，图像聚类

输入格式为 `X[N, d]` 或 `X[N, H, W, ...]`，另有 `y[N]`。使用 `.npz` 或普通、v7.3 `.mat`。MAT 文件的键名可用 `--x-key` / `--y-key` 指定。如数据按特征×样本排列，传 `--layout features-first`。

| 数据 | 准备示例 |
|---|---|
| ORL | 解压后每个身份放在单独目录。运行 `python prepare_data.py orl data/orl --out data/orl.npz`。 [Cambridge AT&T 数据库](https://www.cl.cam.ac.uk/research/dtg/attarchive/facedatabase.html) |
| Coil20 | 原图可用 `python prepare_data.py coil20 data/coil-20-proc --out data/coil20.npz`。也可读取镜像 MAT 的 X/Y 键。 [Columbia COIL-20](https://www.cs.columbia.edu/CAVE/software/softlib/coil-20.php) · [本次验证的 MAT 镜像](https://github.com/zzf495/Reimplementation-of-Attractive-Feature-Selection-and-Clustering-Methods/blob/main/COIL20.mat) |
| USPS | 下载 LIBSVM 的 USPS 文件，运行 `python prepare_data.py usps data/usps.bz2 data/usps.t.bz2 --out data/usps.npz`。仅处理单个 split 时只传一个文件。 [LIBSVM 数据页](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass.html) |
| UMIST | 若为每类一个目录的图像，运行 `python prepare_data.py umist data/umist --out data/umist.npz`。已有 MAT 特征也可直接输入。不同发布版本的样本数可能不同。 [Princeton 数据索引](https://libguides.princeton.edu/facedatabases) |
| CIFAR-10 | 下载 **binary version**，运行 `python prepare_data.py cifar10 data/cifar-10-binary.tar.gz --split test --out data/cifar10.npz`。可用 `--per-class` 明确生成子集。 [Toronto CIFAR-10](https://cave.cs.toronto.edu/kriz/cifar.html) |

表 1 的每个数据集可运行同一条命令。图 6 添加 `--tsne`，图 7 在 Coil20 上用 `--depth-sweep 14` 分别训练每个深度，并输出重建残差。表 2 的 UMIST 应分别传入 `--cluster-variance 0`、`0.1` 和 `0.2`，使用不同输出目录。

```powershell
python run.py cluster --input data/coil20.npz --methods llrr pwc lista --tsne --depth-sweep 14 --out runs/coil20
python run.py cluster --input data/umist.npz --methods llrr pwc lista --cluster-variance 0.1 --out runs/umist-v01
```

项目从数据随机选 40 个字典样本。训练和评价使用同一批无标签样本，是传导式聚类设置。标签只用于 K-means 簇数、评估及可视化，不参与网络训练。ACC 用匈牙利匹配，NMI 用算术平均归一化，PUR 按簇内多数计数。默认将数据映射到 [0,1]，然后加入指定方差的噪声。默认用字典谱范数同步缩放字典和观测，以稳定学习型迭代，输出残差换回缩放前的单位。用 `--dictionary-scale raw` 可以直接使用未做谱范数缩放的字典。观测按确定的随机排列分块编码。代码支持更改缩放、列数和种子。

原文没有给足自然图像网络的训练目标生成过程、原始子集、预处理和随机划分。默认从伪逆系数进行一次 SVT 得到式 (12) 的代理目标，也提供 `--cluster-training reconstruction` 按式 (3) 进行无监督训练。两者均为显式复现选择。运行形状与论文比较矩阵不同时，表 3 的参数量会随字典维数变化。LatLRR、TTLRR 和 OR-TLRR 的外部特征可通过重复传入 `--baseline NAME features.npy` 在同一 K-means 流程中评价。特征行必须保持数据原始顺序。项目提供统一评估入口，这三种第三方基线需另行获取。

## 表 3，模型开销

```powershell
python model_cost.py --m 1024 --p 40 --columns 40 --depth 10 --out runs/model-cost.json
```

统计实际模型参数和本机推理中位耗时。FLOPs 单独按线性更新中的矩阵乘法计算，每次乘加记两次，未计 SVD 和逐元素运算。论文未披露全部计数口径，因此本项保留自己的口径和输入形状。

## 文件和输出

`model.py` 实现算法 1–3、SVT 及其重复奇异值处的稳定梯度、解析误差界。`run.py` 运行训练和实验。`prepare_data.py` 转换数据。`results.json` 记录配置、学习曲线和指标，各实验还保存相应图、模型状态、字典或特征。`validation/` 保存本机实际验证记录。作者完整实验配置缺失，验证结果有实测偏差。


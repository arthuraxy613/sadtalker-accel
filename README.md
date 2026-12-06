# SadTalker-Accel

> 复现 [SadTalker](https://github.com/OpenTalker/SadTalker)（CVPR 2023），并对其推理过程做加速，量化「实时化」的可行性。
>
> *Reproducing SadTalker and accelerating its inference — measuring how close audio-driven talking-face generation is to real-time on a consumer GPU.*

## 核心结论

在 RTX 4060 Laptop（8GB）上，**FP16 半精度把单帧渲染从 195.7 ms 降到 126.8 ms（1.54×）**，分辨率与输出画质不变；而 `torch.compile` 在逐帧 shape 变化的循环里反而退化到 0.80×。

结论：在消费级显卡上，**FP16 是走向实时化最直接有效的第一步**——收益来自显存访存减半，而非算子融合；图编译类优化在这类逐帧动态推理上并不适用。

![SadTalker 单帧延迟对比](figures/latency_comparison.png)

| 配置 | 平均渲染耗时 | 每帧耗时 | 加速比 | 说明 |
|------|------------|---------|--------|------|
| **baseline (FP32)** | 16.44 s | 195.7 ms | 1.00× | 官方默认 |
| **FP16 半精度** | 10.65 s | 126.8 ms | **1.54×** ✅ | 模型 + buffer + 输入全部转半精度 |
| FP16 + torch.compile(aot_eager) | 20.60 s | 245.2 ms | 0.80× ❌ | 逐帧循环 shape 变化，图编译无收益反而变慢 |

> 测试条件：256×256、84 帧、3.38 s 音频；每组配置重复 3 次取平均，**只计纯推理耗时**（排除模型加载）。原始数据见 [`results/benchmark_summary.csv`](results/benchmark_summary.csv)。

**产物**：[256×256 输出视频](results/baseline/baseline_256.mp4) · [512×512 高清输出视频](results/baseline512/baseline_512.mp4)

## 动机

SadTalker 用 3DMM 把「身份 / 表情 / 头部姿态」解耦后分模块学习，解决了 2D 方法普遍的身份失真问题；而 PersonaLive 进一步把 diffusion 推向了实时流式。

本项目希望从**推理加速**的角度，验证「音频驱动的单图说话人脸」向**实时化**迈进的可行性——用可量化的延迟数据回答：在消费级显卡（RTX 4060 Laptop, 8GB）上，SadTalker 能做到多快，瓶颈在哪？

## 基准测试方法

- 用 `scripts/benchmark.py` 精确测量三段推理（CropAndExtract → Audio2Coeff → AnimateFromCoeff）各自的耗时，**排除模型加载时间**（只测纯推理）。
- 每组配置重复 3 次取平均，消除 GPU 首帧预热带来的波动。
- 一键复现：`python scripts/run_benchmarks.py`

## FP16 实现要点（踩坑记录）

把 SadTalker 迁移到 FP16 需要同时处理三处类型，缺一不可：

1. **模型参数**：`module.half()`
2. **register_buffer**：`.half()` 对部分自定义 buffer（如 `AntiAliasInterpolation2d` 的 `weight`）不生效，需手动 `for buf in m.buffers(): buf.data = buf.data.half()`
3. **输入张量**：`generate()` 里 `x['source_image'].type(torch.HalfTensor)`，否则报 `expected scalar type Float but found Half`

另外把 `torch.no_grad()` 换成 `torch.inference_mode()`，减少 autograd 元数据开销。

## 环境与复现

| 项 | 版本 / 配置 |
|----|------------|
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU（8GB） |
| Python | 3.10（通过 `uv` 管理） |
| PyTorch | 2.5.1（CUDA 12.1） |

```bash
# 1. 安装 uv（如未安装）
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# 2. 创建环境
uv venv --python 3.10 .venv
.venv\Scripts\activate

# 3. 安装 PyTorch（CUDA 12.1，国内镜像）
uv pip install torch torchvision --index-url https://mirror.sjtu.edu.cn/pytorch-wheels/cu121

# 4. 安装其余依赖（见 requirements.txt）
uv pip install -r requirements.txt
```

```bash
# 5. 克隆官方仓库到 sadtalker/ 子目录
git clone https://github.com/OpenTalker/SadTalker.git sadtalker

# 6. 下载预训练权重：官方权重由作者发布在 HuggingFace 的 vinthony/SadTalker
#    国内网络可走镜像 hf-mirror.com/vinthony/SadTalker，放到 sadtalker/checkpoints/

# 7. 跑官方 demo
cd sadtalker
python inference.py --driven_audio examples/driven_audio/RD_Radio31_000.wav \
  --source_image examples/source_image/full_body_1.png \
  --result_dir ../results/baseline --still --preprocess full

# 8. 计时对比
python ../scripts/run_benchmarks.py
```

## 目录结构

```
sadtalker-accel/
├── scripts/            # benchmark.py（单次计时）+ run_benchmarks.py（批量取平均）+ make_figure.py
├── results/            # 输出视频 + benchmark_summary.csv
├── figures/            # 加速对比图
├── README.md
└── .gitignore
```

> **说明**：本仓库只包含我编写的加速脚本、基准数据与结果。官方 SadTalker 源码（约 3GB，含模型权重）不在仓库内——请按上面步骤从官方仓库克隆并下载权重。这样既避免仓库过大，也保证代码来源清晰。

## 复现踩坑记录（新环境适配）

SadTalker 发布于 2022 年（torch 1.x 时代），在 **torch 2.5.1 + numpy 1.26** 环境下复现需要解决以下兼容问题：

| # | 问题 | 解决方案 |
|---|------|---------|
| 1 | `basicsr==1.4.2` 依赖 `tb-nightly`（Google 包，国内镜像无）→ 依赖解析失败 | 跳过 basicsr/gfpgan（脸部增强用，非推理必需），只装核心推理依赖 |
| 2 | numpy 版本冲突（torch 2.5.1 要 2.x，SadTalker 要 1.x） | 降到 numpy 1.26.4，两者兼容 |
| 3 | librosa 0.9.2 依赖 `pkg_resources`（新版 setuptools 已移除） | 安装 `setuptools<70` |
| 4 | 系统无 ffmpeg | 从 `imageio-ffmpeg` 复制出独立 ffmpeg |
| 5 | `gfpgan` 无条件 import 导致报错 | 改为惰性导入（仅 `--enhancer` 时才触发） |
| 6 | numpy 1.24+ 移除 `np.float` 别名 | `my_awing_arch.py` 中 `np.float` → `np.float64` |
| 7 | numpy 1.24+ 拒绝异构数组 | `preprocess.py` 中 `np.array([w0, h0, s, t[0], t[1]])` → 加 `float()` 提取标量 |
| 8 | 权重/模型自动下载被墙 | 从 `hf-mirror.com/vinthony/SadTalker` 等国内镜像手动下载 |

## 作者

敖翔宇（Ao Xiangyu），华南师范大学软件工程本科生。GitHub: [@arthuraxy613](https://github.com/arthuraxy613)

## 致谢

本项目基于 **SadTalker: Learning Realistic 3D Motion Coefficients for Stylized Audio-Driven Single Image Talking Face Animation**（CVPR 2023）。

作者：Wenxuan Zhang\*, Xiaodong Cun\*, Xuan Wang, Yong Zhang, Xi Shen, Yu Guo, Ying Shan, Fei Wang（\* 共同一作）。

感谢作者团队开源代码与预训练权重——权重发布于其 HuggingFace 仓库 [vinthony/SadTalker](https://huggingface.co/vinthony/SadTalker)。

文中 3DMM 解耦、ExpNet、PoseVAE 与 3D-aware face render 等设计与实现均归功于原作者；本项目在此基础上只调整了**推理精度与执行路径**（FP16 类型迁移、`torch.inference_mode`、新环境兼容性修复），未改动模型结构与训练流程。

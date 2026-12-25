# MiniCPM5 单模型服务包（实验性）

用生成的模型类接入原生 `vllm serve`，**不是**再写一个调度器，也不是安装后修改默认的 FL 模型注册。本目录的适配器仅装入独立镜像；镜像内启用 `fl_infergen_minicpm5`，**不启用 FL 平台插件**。目标是单张 NVIDIA Hopper 整卡（H20 或 80 GB 级 H100/H800）、MiniCPM5-15B-A2.5B、BF16、eager。其他模型、MIG、多卡、LoRA、量化不在验收范围。

**交付状态：仅供实验，不建议上线。** `0cc6f770` 在 H800 80GB 上已完成实际镜像构建并通过 HTTP 生成文本。[Worker 回执](validation/baseline-h800/worker-proof.json)确认加载了生成模型；[同卡正确性对照](validation/baseline-h800/comparison.json)未通过：三条混合并发请求与官方分别相同 4/12、3/12、0/12 个输出 token，串行也有一条仅相同 2/12。官方串行与并发输出一致，生成路径自身不一致；不能用单个请求成功代替整体验收，也不据此推断根因或性能。

## 使用：准备一次，挂权重启动

1. 在 Linux x86_64 主机准备 Docker、NVIDIA Container Toolkit、兼容固定 CUDA 13.2 镜像的驱动，以及一张已独占分配的空闲 H20 或 80 GB 级 H100/H800（SM 9.0，非 MIG）。预留镜像、约 30 GB 权重及运行缓存空间。后文验收脚本会检查容器实际可见显存和 BF16 运算，不只依据 `nvidia-smi` 显示的驱动版本。
2. 准备 [MiniCPM5 权重快照](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B/tree/060a32668a2363f99451509bac436c103e7c5268)。`MODEL_DIR` 须是平铺的真实文件目录，而非 Git LFS 指针或 HF 缓存符号链接；文件清单和哈希见 [model-lock.json](model-lock.json)。每次启动会读取并校验全部约 30 GB 权重及配置、tokenizer。不要把缓存、日志或其他模型放在该目录。
3. 准备你有权使用的 [InferGen 源码](https://github.com/Micdiane/infergen-repro/tree/0b5f4edb284b2190dfa48a65768ed8412591687e) Git checkout。固定版本未声明开源许可证，本仓库不包含该源码或权重；不要在未获得相应权限时再分发镜像。构建不会从浮动的 main 安装依赖。

```bash
cd experiments/infergen-serving
export MODEL_DIR=/absolute/path/to/materialized-MiniCPM5
export INFERGEN_REPO=/absolute/path/to/authorized-infergen-checkout
export GPU_UUID=GPU-...  # nvidia-smi -L，使用分配给你的空闲 GPU
bash build.sh "$INFERGEN_REPO"  # 默认 fl-infergen-minicpm5:hopper-local；第二参数可指定旧标签
docker run -d --name minicpm5-generated --gpus "device=$GPU_UUID" --shm-size 8g \
  -p 127.0.0.1:8000:8000 -v "$MODEL_DIR:/model:ro" fl-infergen-minicpm5:hopper-local
docker logs -f minicpm5-generated
```

确认 worker 打印 `FL_INFERGEN_READY`，其中类名为 `FLInferGenMiniCPM5ForCausalLM`、28 个分页 attention、56 个 KV 槽。这个标记证明执行了生成类的权重加载，不代表 HTTP 已就绪；另用 `/health` 检查。以下请求不需要 InferGen 客户端。默认只向本机开放，不要直接暴露未鉴权的服务。

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"minicpm5","messages":[{"role":"user","content":"用一句话解释 KV cache。"}],"temperature":0,"max_tokens":64}'
# 保存已启动服务的逐 token 自检结果（不是原生正确性证明）
python3 validation/http_golden.py --output generated.json
docker stop minicpm5-generated && docker rm minicpm5-generated
```

## 自动化边界

| 部分 | 谁负责 |
|---|---|
| 配置/权重 | 服务入口校验快照；适配器用 HF 原始配置构造模型并核对 vLLM 关键字段。 |
| 增量执行计划 | 首次 worker 初始化时从 HF forward 导出并生成，不是随镜像分发预编译 GPU 二进制。 |
| MoE | 人工声明固定版本的 eager 专家模块无跨 token 状态；保留原权重和专家计算。不是通用 MoE 编译器。 |
| KV、请求调度、采样、HTTP | 将注意力映射到 vLLM，复用其分页管理、连续批处理、标准服务接口。 |

固定参数：TP=1、上下文上限 4096、并发上限 4、禁用前缀缓存。镜像拒绝额外启动参数。已有原型在 H20 的小样本离线比较中输出对齐，但 eager 吞吐仅为同模式官方的 22%–27%；独立固定前缀检查也曾有 1/100 个位置 top-1 不同。此包不替代官方生产模型。

## 维护者验收

在已分配的空卡上，将 `CHECKPOINT`、完整物理卡 `GPU_UUID`、`INFERGEN_REPO` 和未使用的 `/data/...` 路径 `VALIDATION_DIR` 设为环境变量，预先缓存 Dockerfile 固定的官方基础镜像，然后执行 `bash validation/nvidia_private_run.sh`（兼容旧入口 `bash validation/h20_private_run.sh`）。采样要求无计算进程、利用率 0%、已用显存不超过 1024 MiB（允许少量驱动保留）；检查不代替调度器的独占分配。

验收先记录型号、显存、驱动、计算能力和 MIG 状态（`hardware.csv`），再在固定基础镜像内运行单卡 BF16 矩阵乘法（`cuda-probe.log`）。通过探针仅说明当前驱动/容器可以执行该运算。脚本随后分别启动官方 eager 和生成模型服务，用相同输入逐 token 比较串行、混合长度并发、重复请求及 chat，保存证据并清理本次容器。既要对齐原生输出，也要确认生成 worker 身份，不能只看请求返回 200。运行日志留在私有验收目录；分享前请脱敏，不需要公开主机名、设备 UUID 或内部路径。

CPU 上可用 `python -B -m unittest discover -s tests -v` 检查预检与验收逻辑。模型图测试另需对应 torch、Transformers 及固定 InferGen 源码；不需要把这些依赖装进 plugin-FL 主环境。

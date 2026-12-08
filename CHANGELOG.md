# 更新记录（H3-Image 昇腾版）

> 本仓库由 [minimax-h3-ascend-uncensored](https://gitcode.com/sazhihou/minimax-h3-ascend-uncensored)
> （视频版）衍生，聚焦 **MiniMax-H3-Image 文生图**在昇腾 910B 上的部署与实测。

## 2026-12-08 · 下载量口径同步（bf16 切换残留清理）

- bf16 切换（2026-11-17）已把 image 档下载量 46GB→**约 66GB**（DiT bf16 40.23GB + 官方 TE
  25.28GB + VAE 1.09GB），但部署横幅与多处脚本注释残留旧数字，新主机按旧数字预留磁盘会
  偏小（全家桶实际约 **128GB** 而非 108GB）。本次全量同步，脚本逻辑零改动：
  - README（中英文）：磁盘前提 ≥150GB→**≥180GB**；image 46GB→66GB；合计 108GB→128GB；
    并行下载预期 45 分钟→55 分钟；首次加载权重 45GB→66GB（bf16 口径）；仅文生图 20→30 分钟
  - `setup.sh` 下载提示、`download_models_image.sh` 头注释（all 108GB / image 46GB）、
    `test_t2i.sh` 超时提示（45GB→66GB）同步
- 改动脚本 `bash -n` 静态校验通过；真机行为无变化，无需复验

### 2026-11-29 续 · 坑 13：ModelScope W8A8 仓 ID 勘误

- 真机下载报 `[E3020] [404] 获取模型目录树失败，record not found`——**仓 ID 写错**：
  `Qwen/Qwen3.8-27B-W8A8` 在 ModelScope / HF / hf-mirror 全部不存在（Qwen 官方未发 W8A8 变体）
- 昇腾 W8A8 权重实际在 **`labelnet/Qwen3.8-27B-W8A8`**（36.44GB，层级分片 + llmc_qconfig.yaml，
  msmodelslim 格式，需 `--quantization ascend`）；已设为脚本默认模型 ID
- 顺带沉淀**仓存在性探活方法**（不能用网页标题，SPA 恒 200）：
  `GET https://modelscope.cn/api/v1/models/<org>/<name>/repo/files?Revision=master&Root=`
- 详见 `docs/踩坑记录-image.md` 坑 13

### 2026-11-29 续 · 改走官方 Docker 镜像（A3）

- **新增 `scripts/deploy_llm_docker.sh`**：用昇腾官方镜像跑 LLM 服务，绕开 aarch64 上的
  PyPI 依赖地狱（坑 11/12）：
  - 镜像默认 `quay.io/ascend/vllm-ascend:v0.32.0rc1-a3`（Atlas A3=910C，依赖全预装）；
    可选 `v0.30.0-a3`（稳定版，与仓库其余文档 pin 一致）、`qwen3.8-a3`（Qwen3.8 专用）、
    `*-a3-openeuler`（openEuler 基底）
  - `pull` 直连 quay 失败时自动回退代理镜像 `m.daocloud.io/quay.ascend/vllm-ascend.<版本>`
  - `run` 按 `/dev/davinci*` 实际数量动态挂设备（davinci_manager / devmm_svm / hisi_hdc
    一并挂上），模型目录与 runtime 以卷挂进容器（`/workspace/models`），`--nethost` 暴露端口
  - `logs` / `status` / `stop` 子命令；token 逻辑与宿主 venv 路径共用同一份
    `runtime/llm-api-key.txt`（600），两套部署方式切换不用重发 token
  - 权重仍建议在**宿主**用 modelscope SDK 下载（容器内下载无断点续传不便），再卷挂进容器
- README 的 LLM 章节改为「Docker 推荐 + 宿主 venv 备选」双路径，中英文同步
- ⚠️ 未真机验证：镜像拉取（quay 国内可达性）、容器内 `--quantization ascend` 加载、
  TP=2 显存分配均待真机确认；`QUANT=none` 为量化报错兜底

## 2026-11-29 · 修复 LLM 部署 aarch64 依赖编译失败（坑 11 / 坑 12）

- 真机反馈：`deps` 阶段 `pip install vllm==0.30.0` 报 `Failed building wheel for
  z3-solver`（`Failed to build 'tilelang' when installing build dependencies`）
- **根因**：vllm 0.30.0 硬依赖 `tilelang==0.1.12`（要求 `z3-solver>=4.13,<4.15.5`），
  pip 解析到的 z3 版本 aarch64 wheel 仅 `manylinux_2_38` 标签，glibc 2.35 主机拒收 →
  回退源码编译 → 编译失败。详见 `docs/踩坑记录-image.md` 坑 11
- **修复**：`deploy_llm_qwen38.sh deps` 在装 vllm 前预装既有 aarch64 wheel 的精确 pin
  （`z3-solver==4.13.0.0` + `tilelang==0.1.12`，`--only-binary=:all:` 强制禁源码构建），
  解析器直接命中不再触发编译。z3 选 4.13.0.0 而非 4.14.0.0：清华镜像只同步到
  4.13.0.0（真机实测），且其 manylinux2014_aarch64 wheel（glibc≥2.17）全兼容
- 依赖认知同步：PyPI vllm wheel 面向 CUDA（钉 torch==2.13.0）；装 vllm-ascend 时
  torch 降回 2.10.0.postX 的 pip check 冲突告警属预期（910C 实测先例口径）
- ⚠️ 修复未真机复验：请重跑 `bash scripts/deploy_llm_qwen38.sh deps`，若还有其它包
  回退源码编译，把首个报错发回

### 2026-11-29 续 · 坑 12：改用「vllm --no-deps + vllm-ascend 供 torch」的最终解法

- **新证据**：阿里/腾讯/华为/官方源**都有** tilelang 0.1.12 的 aarch64 wheel，
  只有清华源滞后；pip 只列出 `0.1.6.post2, 0.1.7`（manylinux_2_27/2_28 标签）→
  **主机 glibc < 2.34**，manylinux_2_34 的 wheel 被 pip 判为不兼容过滤。
  逐个补 wheel 无解（vllm 0.30.0 的 75 项硬依赖里 tilelang / humming-kernels[cu13] /
  zentorch / quack-kernels / tokenspeed-mla / nvidia-cutlass-dsl 全是 CUDA 专属）
- **最终解法**：`deploy_llm_qwen38.sh deps` 改为
  ① `pip install --no-deps vllm==0.30.0`（只装本体，绕开整条 CUDA 依赖链）
  ② `pip install vllm-ascend==0.30.0`（自带 torch==2.10.0 + torch-npu==2.10.0.post7
     + transformers==5.14.1，正配 CANN 9.0.0 主机，且它自己不依赖 tilelang）
  ③ 按 vllm 自身元数据补齐其余硬依赖，自动剔除 torch 家族 / tilelang / CUDA 专属项
     （tilelang 在 vllm 内有 has_tilelang() 守卫，缺失不影响常规推理），
     补齐先 `--only-binary=:all:` 快速失败暴露缺 wheel 的包，再退回允许源码构建
- **备选方案**（写入文档）：官方 Docker 镜像 `quay.io/ascend/vllm-ascend:v0.32.0rc1-a3`
  （Atlas A3 专用、依赖全预装），docker 可用时最省事
- 详见 `docs/踩坑记录-image.md` 坑 11 / 坑 12

## 2026-11-28 · 新增可选 LLM 对话服务（Qwen3.8，token 鉴权 API）

- **新增 `scripts/deploy_llm_qwen38.sh`**：在昇腾主机（910C 1×128GB 口径，910B 理论可行 ⚠️ 未验证）
  一键部署 LLM 对话模型，OpenAI 兼容 API + `--api-key` Bearer token 鉴权：
  - 版本口径对齐 vllm-ascend 官方 Installation 文档 CANN 9.0.0 的验证组合：
    **vllm 0.30.0 + vllm-ascend 0.30.0 + torch/torch_npu 2.10.0 + NNAL 9.0.0**（Python 3.10~3.12）；
    与镜像 `cann_9_0_0-py3.11-a3-arm` 匹配，禁止手动混搭版本
  - 默认模型 `labelnet/Qwen3.8-27B-W8A8`（~36.4GB，ModelScope 源断点续传；昇腾 msmodelslim W8A8 层级分片格式，
    需 `--quantization ascend`；910C 2×64GB TP=2 有公开
    实测先例）；`LLM_MODEL_ID=Qwen/Qwen3.8-27B` 可切 BF16 全量（~54GB）
  - **独立 venv `runtime/venv-llm`**：不触碰系统 torch/torch_npu，与 ComfyUI venv（venv045）
    完全隔离，两服务可并存（NPU 显存不能同时满载，需错峰或下调 utilization）
  - token 自动生成并落盘 `runtime/llm-api-key.txt`（chmod 600），也可 `LLM_API_KEY` 指定；
    子命令 `deps / download / serve / status / all`，`BG=1` 后台运行
  - 安全纪律沿用仓内口径：`LLM_MODEL_ID` 白名单校验（禁 `..` 与特殊字符，路径穿越防护），
    模型下载走 ModelScope 官方 SDK（无手工拼接 URL），`status` 仅探测本机回环地址
- **新增 `scripts/test_llm_api.sh`**：冒烟测试（无 token 期待 401 → 带 token 期待 200 →
  关思考模式真实对话一次，仅访问 127.0.0.1）
- README 增补「可选：LLM 对话服务」章节（中英文）；MiniMax-H3-Image 本体是图像生成模型，
  不具备对话/编程能力，本节为互补能力而非出图链路变更
- ⚠️ **未经真机验证**：版本 pin 与启动参数按 vllm-ascend 官方文档 + 910C 公开实测案例
  （HiDevLab A3 · Qwen3.8-27B-W8A8 · 2026-11）静态整理，真机验证由所有者完成；`W8A8`
  权重如报量化不支持，用 `QUANT=none` 重试

## 2026-11-17 · 统一 v0.45.4 单服务方案

- **部署口径变更**：废弃 "0.32 视频主服务（8188）+ 0.45.4 worktree 副本（8189）" 双服务结构，
  主目录 `/mnt/workspace/ComfyUI` 直接升级到 v0.45.4，**单端口 8188 单服务**
- `scripts/setup_image.sh` 重写为统一升级脚本：
  - **全新机器直接浅克隆 v0.45.4**（`git clone --depth 1 --branch v0.45.4`，`--branch` 支持
    tag，无需先拉默认分支再 checkout）；已有 0.32 旧仓走备份升级流程
  - 升级前自动备份主目录本地改动（0.32 昇腾补丁等）到 `runtime/upgrade-backup-*`，
    备份内含回滚命令（`previous-head.txt` + `local-changes.patch`）
  - venv（过滤 torch 系）+ cast_weight device 守卫补丁逻辑不变，幂等
- `scripts/start_comfyui.sh` 合并为唯一启动脚本：venv PATH 前置、去掉 `--cache-classic`
  （坑 7）与 0.32 补丁时代的多卡并行联动；默认端口 8188
- `scripts/start_comfyui_image.sh` 删除；`test_t2i.sh` 默认端口改 8188
- 安全整改：移除 `scripts/set_npu_count.py`（0.32 时代视频多卡并行配置工具，统一后已无引用；
  含 env 路径拼接无校验的路径穿越风险点）。视频并行配置仍可用姊妹仓库的同名工具
- `scripts/download_models_image.sh` 扩展为全家桶：`image` / `video` / `all` 三档 +
  `WITH_LORA=1` 可选 Turbo LoRA，双官方仓寻源（TE 同名同内容共用，不重复下载）；
  补 scope 参数校验
- **保留视频版仓库**（[sazhihou/minimax-h3-ascend-uncensored](https://gitcode.com/sazhihou/minimax-h3-ascend-uncensored)
  `scripts/dl_models.py`）**的全部下载地址**：
  - 完整版 `fl2va_int8_convrot`（34GB，视频段默认档；`LOWVRAM=1` 时与视频版 `--lowvram`
    一致地换 pruned 21GB）
  - `video_vae_int8_convrot`（INT8 视频 VAE，32GB 低配档工作流用）
  - 无审查 heretic TE（ethanfel 仓，26.4GB）：地址保留，但本仓库**默认改为不下载**
    （`WITH_HERETIC_TE=1` 开启）——非官方渠道 convrot 档，layer_conf 与 0.45 官方加载器
    兼容性未验证（大概率踩坑 ①）；0.32 口径视频服务可继续使用
- **全新主机部署流程默认包含图生视频模型下载**：README 三步法第 ② 步在
  `setup.sh`（部署 + 文生图 46GB）后紧跟 `download_models_image.sh video`
  （图生视频 62GB），合计约 108GB，磁盘前提同步上调至 ≥150GB
- **移植视频版分片并行下载器** `scripts/dl_models_fast.py`（引擎来自视频版仓库
  `dl_models.py` 真机实测：32 连接/文件 × 2 文件并行，聚合 ~40MB/s；分片级断点续传
  `.p<offset>`；精确大小校验 + 预期字节数防限流错误页；仅允许 `https://hf-mirror.com` 源）。
  `download_models_image.sh` 默认走它，无 python3/requests 时自动回退单连接 curl；
  `MAX_CONN` / `FILES_PARALLEL` 可调并发
- **修复官方 TE 下载 URL**：Comfy-Org/MiniMax-H3-Image 仓内**不存在** `text_encoders/official/`
  路径（API 实证），`official/` 只是本地隔离目录、不应出现在 URL 里——原 URL 会 404 拿到
  错误页。现脚本仓内路径与本地路径分离（`add <仓库> <仓内路径> <本地路径> <字节>`），
  下载 URL 改用仓内真实路径 `text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors`
- 下载脚本新增启动提醒横幅（档位/文件数/总量/磁盘余量检查）
- **新增下载进度观测**：`scripts/dl_progress.sh` 进度快照（每文件 du 实测落盘字节 vs
  预期大小的百分比 + 总计 + 活动分片数，配 `watch -n 10` 刷新）；分片下载器 reporter
  每 30s 增加每文件百分比输出；curl 回退模式补 `--progress-bar` 进度条
- **修复：下载引擎内嵌自包含**。曾以独立 `scripts/dl_models_fast.py` 分发，该文件漏入库时
  主机端 `python3: can't open file` → 静默退化为 curl 慢速（真机复现）。现引擎以 heredoc
  内嵌于 `download_models_image.sh`，运行时落临时文件执行，**单文件自包含**，杜绝
  "配套文件缺失"故障；独立 `.py` 已移除
- `setup_image.sh` 新增 **`REDEPLOY=1` 重新部署模式**：停旧服务 → 旧主目录整体挪走留档
  （`ComfyUI-old-<时间戳>`，同盘改名不耗时）→ 全新克隆 v0.45.4 → `models` / `output` /
  `user` 自动迁回（`custom_nodes` 不迁回，0.32 时代插件与 0.45 不兼容）→ venv + 补丁；
  适合老目录状态混乱时的推倒重来，模型无需重新下载
- **修复启动脚本覆盖 PATH 导致 comfy_kitchen 导入崩溃**（踩坑记录坑 8）：PATH 改前置
  保留 CANN 编译器目录 + bisheng 自动探测注入 `TRITON_NPU_COMPILER_PATH`；
  `start_comfyui.sh` 启动前打印日志位置与测试指引
  （真机复验：修复后 comfy_kitchen 正常导入，且 comfy-kitchen 0.2.41 自带
  **Ascend 原生后端**，INT8/convrot 算子走 NPU 原生实现）
- **修复 venv 依赖过滤误伤 torchsde**（踩坑记录坑 4 补充）：`^torch` 前缀 grep 把
  独立包 torchsde 一起滤掉（真机复现 `No module named 'torchsde'`），改为精确排除
  torch/torchvision/torchaudio 三件套
- **新增工作流两份 + 三份全部专业化重构**（节点接线对照官方模板
  `video_minimax_h3_i2v.json` / `image_minimax_h3_t2i.json`）：
  - 采样栈统一升级为官方架构：`RandomNoise → KSamplerSelect → BasicScheduler →
    BasicGuider → SamplerCustomAdvanced`（BasicGuider 单条件 ≡ cfg 1.0，噪声/采样器/
    调度器解耦）；NPU 上不挂 `ModelAttentionBackend`（comfy kitchen attention 未验证）
  - `minimax_h3_image_t2i_api.json`：文生图（image DiT，6 步 euler/simple，结构专业化，
    采样语义与已验证链一致）
  - `minimax_h3_i2v_api.json`：图生视频——LoadImage 首帧 → MiniMaxH3ImageToVideo
    （自带 LATENT）→ 专业采样栈（20 步 res_multistep/simple）→ 视频/音频双 VAEDecode
    → CreateVideo(fps=24) → SaveVideo
  - `minimax_h3_t2i_i2v_api.json`：文生图→图生视频一键链——t2i 在 1344×768 出图
    直接作首帧（中间帧经 SaveImage 留档），两颗 DiT 共享同一 CLIPLoader（TE 只加载一次）
  - 文生图两份采样语义已验证；视频链路 ⚠️ 未验证
- **新增双模块控制台工作流** `workflows/minimax_h3_studio_ui.json`（UI 格式）：
  图片模块默认开启（Queue 先出图），视频模块默认旁路（框选整组 Ctrl-B 解除后 Queue，
  自动完成 文生图→图生视频 一条龙）；同 seed 同图保证首帧与上次完全一致；工作流内附
  使用说明节点；拓扑经脚本校验（30 条连线双向一致、旁路 13/活动 12）
- **新增 4K 直出文生图工作流** `workflows/minimax_h3_t2i_4k_api.json`：
  3840×2160（8.3MP，节点上限 20MP 内）+ `VAEDecodeTiled`(tile 1024) 分块解码防 OOM；
  4K 直出未实测，OOM 退 `LOWVRAM=1` 或 2MP+潜空间放大
- **studio 控制台增强为唯一主力工作流 + 收敛工作流目录**：
  - 图片模块升级：**4K（3840×2160）直出** + **30 步 res_multistep**（官方画质口径，
    原注释"30 默认、50 细节最多"）+ `VAEDecodeTiled`(tile 1024) 分块解码防 OOM
  - 新增首帧自动解耦支路：4K 图经 `ImageScaleToTotalPixels`(0.9MP) 缩放后喂给视频模块，
    一次 Queue 完成 4K 出图 → 视频；`SaveImage` 前缀改 `h3image_studio_4k`
  - **移除被替代的 4 份独立工作流**：`minimax_h3_image_t2i_api.json`（已验证的 6 步
    快速链，语义并入 studio 图片模块）、`minimax_h3_i2v_api.json`、
    `minimax_h3_t2i_i2v_api.json`、`minimax_h3_t2i_4k_api.json`；最终保留
    `minimax_h3_studio_ui.json`（主力）+ `image_minimax_h3_t2i.json`（官方模板对照）
  - 快速预览口径：steps 调回 6 + 分辨率 1344×768 即秒级出图
- **新增服务看门狗** `scripts/watchdog.sh`（真机反馈：出图后偶发假死——进程活着、
  SSH 正常、网页打不开，需手动重启+重新转发端口）：每 30s 探测 /system_stats，
  连续 3 次失败自动杀进程并拉起（tmux 里 nohup 挂载；watchdog.pause 文件可暂停）；
  `start_comfyui.sh` 新增 `NO_SMART_MEM=1` 开关（关闭 RAM pressure cache，
  假死嫌疑源之一）；README 新增假死处理 FAQ（py-spy 抓栈 + npu-smi + free 三件套）
- **4K bf16 OOM 真机定位 + 显存账本入文档**：bf16 DiT 38.4GB + TE 25.9GB = 64.3GB
  超单设备 61GB（2MP 靠乒乓卸载腾挪成功，4K 激活压穿）——4K 跑 bf16 需 `LOWVRAM=1`；
  或换 int8 DiT（46GB 从容，6 步口径复验中）。另真机踩坑：**denoise 0.9 残留噪声**
  （文生图必须 1.0），已写入 studio 说明与 README
- **image DiT 切换 bf16 全量**（真机反馈：4096×2304 合法网格下 int8 版仍糊，疑似
  量化高分退化）：下载清单/studio 控制台/test_t2i.sh 全部切换到
  `minimax_h3_image_pruned_bf16.safetensors`（40.23GB，官方标注 full precision），
  int8 退出下载清单（主机端旧文件由所有者验证 bf16 后自行删除）；
  image 档下载量 46GB→约 66GB；⚠️ bf16 版 4K 清晰度待真机复验
- **修复烧图脏斑（真机反馈）+ 新增踩坑记录坑 10**：studio 图片模块曾用 30 步
  res_multistep（参数误抄自官方 fl2va 模板）——image 模型是蒸馏调度，docs 明确
  **6 步 euler/simple cfg=1**，超步数烧图（皮肤/衣物脏斑+发软，2048×1152 真机复现）。
  已回退 6 步 euler；连带说明：坑 9 的 int8/bf16 与分辨率对比需在 6 步口径下重做
- **修复 4K 直出发糊（真机反馈）+ 新增踩坑记录坑 9**：分辨率必须在 **32 倍数网格**——
  3840×2160 的 2160 非 32 倍数（÷32=67.5），网格错位导致整图发软；4K 正确尺寸
  **4096×2304**。连带纠正文档口径错误：H3 **image** 模型原生支持约 16MP 直出
  （官方示例 4096×4096 / 5472×3072，无需放大链），此前误引 video 模型的"1MP/768
  短边"口径。studio 默认回退已验证清晰的 2048×1152，内嵌说明更新
- **路径 A 激活脚本就绪** `scripts/enable_ggml_cann.sh`（baseline / patch / build 三
  子命令，幂等）：按内嵌树 pin（llama.cpp 3cf03257）精确恢复被 vendoring 裁剪的
  `ggml/src/ggml-cann/` 实现与 GGML_CANN CMake 开关（自包含块注入，避开上游 if 嵌套）；
  勘察补充：内嵌树 `ggml/include/ggml-cann.h` 已在场，双 ggml 结构（引擎精简版 /
  vision 完整版）中恢复的是完整版
- **新增 Strata → 昇腾 NPU 适配路线图** `docs/strata-npu-适配路线图.md`：源码实盘分析
  Strata 引擎（Niko1221/Strata，45.8k★，C++/CUDA-first）后给出三条路径——
  A. 激活内嵌 ggml 的 CANN 后端（注册钩子已存在，上游 ggml-cann 实现现成，天~周级）；
  B. 自有 CUDA 内核 Ascend C 重写（月级）；C. 绕过 Strata 直接 llama.cpp+ggml-cann。
  含 910C 内存账本（Qwen3.8-Flash-Next IQ3_S 54.8GB 从容；V4.1 Flash 1-bit 233GB
  ⚠️ 可试速度未验证）、阶段计划与风险清单；⚠️ 全部性能数字为预估未真机验证
- **新增古风提示词范本** `workflows/prompt_gufeng_4k.md`：约 500 字中文长提示词
  （月下剑舞·竹海仙山场景，主体/环境/光影/构图/色调/风格七维要素拆解表 + studio
  配套参数与快速预览口径），studio 两处提示词同步换为中文版（Qwen3-VL 中英双语
  原生支持；中文出图质量未实测，README 已标注对比方法）
- **910C 口径**：Atlas A3（1 卡 128GB，系统呈现 davinci0/1 双 64GB 设备）实测进行中，
  脚本全自动适配无需改动；对 ComfyUI 的显存形态与 910B 双卡相同（v0.45 原生不做卡间
  切分，超单设备部分走内存卸载）；README 新增视频时长上限（≈15s / 345 帧）与 4K 直出 FAQ
- **未验证项（升级先行，真机复验待做）**：
  - 统一部署脚本本身（升级/备份/回滚路径）未在 910B 真机复验
  - 0.32 昇腾视频适配补丁（comfy-ui-changes.patch）与 Turbo 采样节点在 v0.45.4 下的
    兼容性未知，视频链路暂按不可用处理（模型可先行下载）
  - 0.32 口径完整视频方案仍见姊妹仓库 [minimax-h3-ascend-uncensored](https://gitcode.com/sazhihou/minimax-h3-ascend-uncensored)

## 2026-11-17 · 首个公开版本

- **910B 2×64G 真机跑通 H3-Image 文生图**（6 步蒸馏采样，2048×1152 出片）
- **ComfyUI v0.45.4 worktree 副本方案**：与 0.32 视频主服务共存，主服务零改动
  - `scripts/setup_image.sh`：一键部署（worktree + venv + 兼容性补丁，幂等）
- **模型三件套脚本化**：`scripts/download_models_image.sh`
  - Comfy-Org/MiniMax-H3-Image 官方档（DiT convrot 19.5G + 官方 TE 25.3G + image VAE 1.1G）
  - hf-mirror 直连，大小校验 + 断点续传
  - **TE 必须官方版并放 `official/` 子目录**：旧档 layer_conf 与 0.45 官方加载器不兼容
    （`JSONDecodeError: char 0`），详见 `docs/踩坑记录-image.md` 坑 2
- **cast_weight device 守卫补丁**：torch_npu 劫持 `nn.Module.to()` 后以 device 调用钩子，
  ComfyUI 0.45 实现取 `input.dtype` 崩溃（`AttributeError`），sed 补丁自动注入
  （`docs/踩坑记录-image.md` 坑 3）
- **工作流两份**：官方 UI 模板（subgraph）+ API 格式（`/prompt` 直用）+ 一键测试脚本
- 实测数据：46GB 模型 hf-mirror ~20MB/s 约 40 分钟；首次加载 45GB 权重后 6 步采样秒级出片

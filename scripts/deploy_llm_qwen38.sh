#!/usr/bin/env bash
# Qwen3.8-27B LLM 服务一键部署（昇腾 910C，vLLM + vllm-ascend，OpenAI 兼容 API + token 鉴权）
#
# 与 ComfyUI 出图服务（8188）互相独立：本脚本装在独立 venv，不动系统 python 的
# torch/torch_npu，也不依赖 ComfyUI venv；两服务可同时运行（显存预算见下）。
#
# 版本口径（vllm-ascend 官方 Installation 对应 CANN 9.0.0 的验证组合，勿手动混搭）：
#   vllm == 0.30.0    vllm-ascend == 0.30.0    torch / torch_npu == 2.10.0
#   CANN == 9.0.0（镜像 cann_9_0_0-py3.11-a3-arm 自带）    NNAL == 9.0.0（libatb.so）
#   Python >= 3.10, < 3.13（镜像 py3.11 满足）
#
# 模型口径（默认 W8A8 量化版，910C 2×64GB TP=2 有公开实测先例）：
#   labelnet/Qwen3.8-27B-W8A8   权重 ~36.4 GiB（ModelScope 源，断点续传）
#   （昇腾 msmodelslim W8A8 层级分片格式，含 llmc_qconfig.yaml，
#     需 vllm serve --quantization ascend 加载）
#   备选 LLM_MODEL_ID=Qwen/Qwen3.8-27B（BF16 ~54 GiB，同源可下，TP=2 直载）
#   Qwen3.8-27B 为 27B 稠密多模态模型（LiveCodeBench v6 90.3 / SWE-bench Pro 61.7，
#   官方报告值），可处理编程问题；默认开启思考模式，可按请求关闭。
#
# 用法:
#   bash scripts/deploy_llm_qwen38.sh deps       # ① 环境自查 + venv + 精确 pin 依赖
#   bash scripts/deploy_llm_qwen38.sh download   # ② 下载模型权重（~36GB，断点续传）
#   bash scripts/deploy_llm_qwen38.sh serve      # ③ 启动 OpenAI 兼容 API（前台，token 鉴权）
#   BG=1 bash scripts/deploy_llm_qwen38.sh serve # ③ 后台启动（nohup，日志落 runtime）
#   bash scripts/deploy_llm_qwen38.sh all        # ①→②→③ 一条龙
#   bash scripts/deploy_llm_qwen38.sh status     # 查看服务状态（/v1/models 探活）
#
# 常用环境变量:
#   LLM_MODEL_ID   模型仓 ID（默认 labelnet/Qwen3.8-27B-W8A8；仅允许字母数字 ./_-，禁 ..）
#                   BF16 全量备选：LLM_MODEL_ID=Qwen/Qwen3.8-27B（~54GB，不加 --quantization）
#   LLM_PORT       API 端口（默认 8000）
#   LLM_API_KEY    手动指定鉴权 token；不设则自动生成并落盘 runtime/llm-api-key.txt（600）
#   LLM_TP         tensor-parallel 度（默认按 davinci 设备数自适应，910C=2）
#   LLM_MAX_LEN    max-model-len（默认 32768，可上调至 262144，KV 显存随之增长）
#   QUANT          量化模式（默认 ascend；报不支持时可用 QUANT=none 去掉 --quantization 重试）
#   BG             serve 时是否后台运行（默认 0 前台）
#
# 显存预算（910C 1×128GB，呈现 davinci0/1 双 64GB）:
#   W8A8 权重 ~36GB + KV cache（32K 上下文 × 32 并发预算）→ gpu-memory-utilization 0.90，
#   与 ComfyUI 文生图（DiT 40GB + TE 25GB）**不可同时满载**；同机双服务请下调
#   LLM_TP=1（单芯 64GB 装不下 W8A8 全量 + KV，仅 BF16 也不行）——实际上两服务同时
#   跑大模型需要按 0.45 左右的 utilization 各自限流，或错峰使用。默认按独占 NPU 设计。
#
# ⚠️ 本脚本未经真机验证（部署口径按 vllm-ascend 官方文档 + 910C 公开实测案例静态整理），
#    真机验证由所有者完成；首次运行建议先 `deps`，再 `download`，最后 `serve` 分步执行。
set -euo pipefail

# ---------- 常量与口径（路径全部为固定常量，禁止外部注入路径片段） ----------
RUNTIME="/mnt/workspace/runtime"
VENV_DIR="${LLM_VENV:-$RUNTIME/venv-llm}"
MODEL_ROOT="/mnt/workspace/models/llm"
API_KEY_FILE="$RUNTIME/llm-api-key.txt"
PID_FILE="$RUNTIME/llm.pid"
LOG_FILE="$RUNTIME/llm.log"

VLLM_VER="0.30.0"
VLLM_ASCEND_VER="0.30.0"
# 坑 11/12：vllm 0.30.0 的 PyPI wheel 面向 CUDA 构建，硬依赖 tilelang==0.1.12
# （连带 z3-solver，aarch64 wheel 标签 manylinux_2_34/2_38 与主机 glibc 常不匹配，
#  回退源码编译直接失败）+ 一串 CUDA 专属包（humming-kernels[cu13] / zentorch /
#  quack-kernels / tokenspeed-mla / nvidia-cutlass-dsl …）。aarch64 上逐个补 wheel
#  是无底洞（镜像同步还各滞后不同版本）。
# 解法（脚本已固化）：**vllm 用 --no-deps 只装本体**，torch 家族交给 vllm-ascend
# （vllm-ascend 0.30.0 钉 torch==2.10.0 + torch-npu==2.10.0.post7 + transformers==5.14.1，
#  正配 CANN 9.0.0 主机），tilelang/CUDA 专属项按 vllm 自身元数据剔除——vllm 里所有
#  tilelang 用法都有 has_tilelang() 守卫（MHC 算子 / DeepSeek-V4 路径），缺失不影响常规推理。
PIP_INDEX="https://pypi.tuna.tsinghua.edu.cn/simple"
PIP_INDEX_FALLBACK="https://mirrors.aliyun.com/pypi/simple/"
ASCEND_PYPI="https://mirrors.huaweicloud.com/ascend/repos/pypi/"

MODEL_ID="${LLM_MODEL_ID:-labelnet/Qwen3.8-27B-W8A8}"
PORT="${LLM_PORT:-8000}"
BG="${BG:-0}"
QUANT="${QUANT:-ascend}"
MAX_LEN="${LLM_MAX_LEN:-32768}"

SUBCMD="${1:-all}"

# 模型仓 ID 白名单校验：仅字母数字、点、斜杠、连字符；禁止 .. 与首尾斜杠（路径穿越防护）
if ! printf '%s' "$MODEL_ID" | grep -qE '^[A-Za-z0-9][A-Za-z0-9./-]*[A-Za-z0-9]$' \
   || printf '%s' "$MODEL_ID" | grep -q '\.\.'; then
  echo "!! LLM_MODEL_ID 非法（仅允许 字母数字./- 且不含 ..）: $MODEL_ID"
  exit 1
fi
MODEL_DIR="$MODEL_ROOT/$(printf '%s' "$MODEL_ID" | awk -F/ '{print $NF}')"

# ---------- 公共：CANN / NNAL 环境 ----------
source_ascend_env() {
    local p found=""
    for p in /usr/local/Ascend/ascend-toolkit "$HOME/Ascend/ascend-toolkit" /home/*/Ascend/ascend-toolkit; do
        [ -f "$p/set_env.sh" ] && found="$p" && break
    done
    [ -z "$found" ] && { echo "!! 未找到 CANN（ascend-toolkit/set_env.sh）"; exit 1; }
    echo "CANN: $found"
    set +u; source "$found/set_env.sh"; set -u
    # NNAL 提供 libatb.so（vllm-ascend 高级张量算子依赖）；CANNLab 镜像一般自带
    for p in /usr/local/Ascend/nnal "$HOME/Ascend/nnal"; do
        if [ -f "$p/atb/set_env.sh" ]; then
            set +u; source "$p/atb/set_env.sh"; set -u
            echo "NNAL: $p"
            return 0
        fi
    done
    echo "!! 未找到 NNAL（nnal/atb/set_env.sh）：运行时报 libatb.so not found 需补装 NNAL 9.0.0"
}

# ---------- 子命令 ①：deps（环境自查 + venv + 依赖） ----------
do_deps() {
    echo "========== 环境自查 =========="
    command -v npu-smi >/dev/null 2>&1 && npu-smi info | head -12 \
        || echo "!! npu-smi 不可用：NPU 驱动未就绪"
    local ndev
    ndev=$(ls -d /dev/davinci[0-9]* 2>/dev/null | wc -l)
    echo "davinci 设备数: $ndev"
    [ "$ndev" -lt 1 ] && { echo "!! 未发现昇腾 NPU 设备"; exit 1; }

    local pyver
    pyver=$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')
    echo "系统 python3: $pyver（需 3.10~3.12）"
    local minor="${pyver#*.}"
    if [ "${pyver%%.*}" -ne 3 ] || [ "$minor" -lt 10 ] || [ "$minor" -gt 12 ]; then
        echo "!! python 版本不满足 vllm-ascend 要求（>=3.10, <3.13）"
        exit 1
    fi

    local need_gb=45   # W8A8 实际 36.4GB，留余量
    case "$MODEL_ID" in
        *W8A8*) need_gb=45 ;;
        *) need_gb=70 ;;   # BF16 全量 ~54GB
    esac
    mkdir -p "$MODEL_ROOT"
    local avail_gb
    avail_gb=$(df -BG "$MODEL_ROOT" | awk 'NR==2{gsub("G","",$4); print $4}')
    echo "$MODEL_ROOT 可用: ${avail_gb}G（本模型需要约 ${need_gb}G）"
    [ "$avail_gb" -lt "$need_gb" ] && { echo "!! 磁盘余量不足"; exit 1; }

    echo "========== 创建 venv 并安装依赖（精确 pin，勿混搭） =========="
    [ -d "$VENV_DIR" ] || python3 -m venv "$VENV_DIR"
    "$VENV_DIR/bin/pip" install --upgrade pip
    "$VENV_DIR/bin/pip" config set global.index-url "$PIP_INDEX"
    # ① vllm 本体只装本体（--no-deps）：避开 tilelang/z3-solver 源码编译陷阱与
    #    一串 CUDA 专属硬依赖（坑 11/12）
    echo "… 安装 vllm==${VLLM_VER}（--no-deps，跳过 tilelang / CUDA 系依赖）"
    "$VENV_DIR/bin/pip" install --no-deps "vllm==${VLLM_VER}"
    # ② vllm-ascend：自带 torch==2.10.0 + torch-npu==2.10.0.post7 + transformers==5.14.1
    #    （正配 CANN 9.0.0 主机；torch-npu 2.10.0.post7 有 manylinux_2_28_aarch64 wheel）
    echo "… 安装 vllm-ascend==${VLLM_ASCEND_VER}（含 torch / torch-npu 精确 pin）"
    "$VENV_DIR/bin/pip" install "vllm-ascend==${VLLM_ASCEND_VER}" \
        || "$VENV_DIR/bin/pip" install --extra-index-url "$ASCEND_PYPI" "vllm-ascend==${VLLM_ASCEND_VER}"
    # ③ 按 vllm 自身元数据补齐其余硬依赖，剔除 torch 家族与 CUDA 专属项
    #    （tilelang 在 vllm 内有 has_tilelang() 守卫，缺失不影响常规推理）
    echo "… 补齐 vllm 其余硬依赖（自动剔除 torch 家族 / tilelang / CUDA 专属）"
    "$VENV_DIR/bin/python" - "$VENV_DIR/bin/pip" <<'PYDEPS'
import importlib.metadata as md
import re
import subprocess
import sys

SKIP = (
    "torch", "torchvision", "torchaudio", "torchcodec",   # 由 vllm-ascend 提供
    "tilelang",                                          # CUDA 专属，vllm 内有守卫
    "nvidia-", "flashinfer", "humming-kernels", "zentorch",
    "quack-kernels", "tokenspeed-mla", "b12x", "helion",
    "nvtx", "instanttensor",
)

reqs = md.requires("vllm") or []
keep = []
for r in reqs:
    if "extra ==" in r:            # extras 默认可不装
        continue
    name = re.split(r"[<>=!~;\[ ]", r)[0].strip().lower()
    if name.startswith(SKIP):
        continue
    keep.append(r)

print(f"需补齐 {len(keep)} 个依赖")
if not keep:
    sys.exit(0)

pip = sys.argv[1]
# 先强制只用二进制 wheel：失败会立刻报出是哪个包没有 aarch64 wheel，
# 避免陷入长时间的 Rust/C++ 源码编译（真机 2026-11-29 的教训）
res = subprocess.run([pip, "install", "--only-binary=:all:", *keep])
if res.returncode != 0:
    print("!! 有包缺少可用的 aarch64 wheel（或镜像未同步），再试允许源码构建…")
    subprocess.check_call([pip, "install", *keep])
PYDEPS
    "$VENV_DIR/bin/pip" install "modelscope"
    "$VENV_DIR/bin/python" - <<'PYVER'
import vllm
from importlib.metadata import version
print("vllm:", vllm.__version__, "| vllm-ascend:", version("vllm-ascend"))
PYVER
    echo "依赖就绪。下一步: bash scripts/deploy_llm_qwen38.sh download"
}

# ---------- 子命令 ②：download（ModelScope 源，断点续传） ----------
do_download() {
    [ -x "$VENV_DIR/bin/python" ] || { echo "!! 先执行 deps 子命令"; exit 1; }
    mkdir -p "$MODEL_DIR"
    echo "下载 $MODEL_ID -> $MODEL_DIR（ModelScope 官方 SDK，自带断点续传）"
    "$VENV_DIR/bin/modelscope" download --model "$MODEL_ID" --local_dir "$MODEL_DIR"
    echo "模型就绪: $MODEL_DIR"
    du -sh "$MODEL_DIR" || true
    echo "下一步: bash scripts/deploy_llm_qwen38.sh serve"
}

# ---------- 子命令 ③：serve（OpenAI 兼容 API + token 鉴权） ----------
do_serve() {
    [ -x "$VENV_DIR/bin/python" ] || { echo "!! 先执行 deps 子命令"; exit 1; }
    [ -d "$MODEL_DIR" ] || { echo "!! 模型目录不存在: $MODEL_DIR（先执行 download）"; exit 1; }

    source_ascend_env
    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy || true
    # venv 前置而非覆盖（保留 CANN 注入的编译器路径，同 start_comfyui.sh 的坑 8 结论）
    export PATH="$VENV_DIR/bin:$PATH"

    # token：外部指定 > 已落盘 > 自动生成
    local api_key=""
    if [ -n "${LLM_API_KEY:-}" ]; then
        api_key="$LLM_API_KEY"
    elif [ -s "$API_KEY_FILE" ]; then
        api_key="$(cat "$API_KEY_FILE")"
    else
        mkdir -p "$RUNTIME"
        api_key="$(openssl rand -hex 24 2>/dev/null || head -c 24 /dev/urandom | od -An -tx1 | tr -d ' \n')"
        printf '%s' "$api_key" > "$API_KEY_FILE"
        chmod 600 "$API_KEY_FILE"
        echo "已生成 API token 并写入 $API_KEY_FILE（chmod 600）"
    fi
    echo "API token: ${api_key:0:6}…（完整值见 $API_KEY_FILE；调用时放 Authorization: Bearer <token>）"

    # TP 自适应：davinci 设备数（910C 呈现 davinci0/1 → TP=2）
    local ndev tp
    ndev=$(ls -d /dev/davinci[0-9]* 2>/dev/null | wc -l)
    tp="${LLM_TP:-$ndev}"
    [ "$tp" -lt 1 ] && tp=1
    echo "NPU: $ndev 设备  tensor-parallel-size=$tp  max-model-len=$MAX_LEN  quant=$QUANT"

    local quant_args=()
    [ "$QUANT" != "none" ] && quant_args=(--quantization "$QUANT")

    local SERVE_ARGS=(
        "$MODEL_DIR"
        --host 0.0.0.0
        --port "$PORT"
        --served-model-name "$MODEL_ID"
        --api-key "$api_key"
        --tensor-parallel-size "$tp"
        --max-model-len "$MAX_LEN"
        --max-num-batched-tokens 8192
        --max-num-seqs 32
        --block-size 128
        --dtype auto
        --gpu-memory-utilization 0.90
        --trust-remote-code
        --enable-chunked-prefill
        "${quant_args[@]}"
    )

    if [ "$BG" = "1" ]; then
        echo "后台启动：日志 $LOG_FILE"
        nohup "$VENV_DIR/bin/vllm" serve "${SERVE_ARGS[@]}" >> "$LOG_FILE" 2>&1 &
        echo $! > "$PID_FILE"
        echo "PID: $(cat "$PID_FILE")（探活: bash scripts/deploy_llm_qwen38.sh status）"
    else
        echo "前台启动（Ctrl-C 停止；日志推荐 BG=1 后台方式）"
        exec "$VENV_DIR/bin/vllm" serve "${SERVE_ARGS[@]}"
    fi
}

# ---------- 子命令：status（探活） ----------
do_status() {
    # 仅探测本机回环地址，无外部请求
    local code
    code=$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $(cat "$API_KEY_FILE" 2>/dev/null || echo none)" \
        "http://127.0.0.1:${PORT}/v1/models" || echo 000)
    case "$code" in
        200) echo "服务正常: http://127.0.0.1:$PORT/v1/models → 200（token 鉴权通过）" ;;
        401) echo "服务在线但鉴权失败（401）：token 与 $API_KEY_FILE 不一致" ;;
        000) echo "服务未响应：可能未启动（BG=1 bash scripts/deploy_llm_qwen38.sh serve）" ;;
        *)   echo "服务返回 HTTP $code（启动中或异常，tail -f $LOG_FILE）" ;;
    esac
}

case "$SUBCMD" in
    deps)     do_deps ;;
    download) do_download ;;
    serve)    do_serve ;;
    status)   do_status ;;
    all)      do_deps && do_download && do_serve ;;
    *)
        sed -n '/^# 用法:/,/^# 显存预算/p' "$0" | head -40
        exit 1
        ;;
esac

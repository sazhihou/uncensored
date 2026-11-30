#!/usr/bin/env bash
# Qwen3.8-27B LLM 服务 —— Docker 部署（昇腾官方 vllm-ascend A3 镜像，OpenAI 兼容 API + token 鉴权）
#
# 为什么改走 Docker：vllm-ascend 的 PyPI 依赖链在 aarch64 上极难装（tilelang/z3-solver
# 源码编译、CUDA 专属硬依赖、镜像同步滞后——见 docs/踩坑记录-image.md 坑 11/12/13）。
# 官方 A3 镜像把 vllm + vllm-ascend + torch/torch_npu + NNAL 全部预装并对齐，
# 拉下来即可跑，是当前最稳的路径。
#
# 镜像标签（quay.io/ascend/vllm-ascend，Atlas A3 = 910C）：
#   v0.32.0rc1-a3   默认（本脚本选取，与 vllm 0.32.0rc1 配套）
#   v0.30.0-a3      稳定版，配套 vllm 0.30.0（与本仓库其余文档的 pin 一致）
#   qwen3.8-a3      Qwen3.8 专用调优镜像（想省事可换）
#   *-a3-openeuler  openEuler 基底版
# 国内拉取慢时可用代理镜像前缀：m.daocloud.io/quay.ascend/vllm-ascend.<版本号去掉 v>
#
# 用法:
#   bash scripts/deploy_llm_docker.sh pull      # 拉镜像（含国内镜像回退）
#   bash scripts/deploy_llm_docker.sh run       # 启动服务（后台，token 鉴权）
#   bash scripts/deploy_llm_docker.sh logs      # 跟踪日志
#   bash scripts/deploy_llm_docker.sh status    # 探活
#   bash scripts/deploy_llm_docker.sh stop      # 停止并清理容器
#
# 环境变量:
#   IMAGE            镜像名（默认 quay.io/ascend/vllm-ascend:v0.32.0rc1-a3）
#   LLM_MODEL_ID     模型仓 ID（默认 labelnet/Qwen3.8-27B-W8A8）
#   LLM_PORT         映射端口（默认 8000）
#   LLM_API_KEY      手动指定 token；不设则自动生成落盘 runtime/llm-api-key.txt（600）
#   LLM_TP           tensor-parallel 度（默认按 davinci 设备数，910C=2）
#   LLM_MAX_LEN      max-model-len（默认 32768）
#   QUANT            量化模式（默认 ascend；报不支持可用 QUANT=none 去掉 --quantization）
#
# 主机侧前置：
#   1) 模型权重先在主机下好（宿主机 venv 里用 modelscope SDK）——
#      /mnt/workspace/models/llm/Qwen3.8-27B-W8A8（本脚本会挂进容器 /workspace/models）
#   2) docker 可用、宿主已装驱动（npu-smi 正常）
set -euo pipefail

IMAGE="${IMAGE:-quay.io/ascend/vllm-ascend:v0.32.0rc1-a3}"
MODEL_ID="${LLM_MODEL_ID:-labelnet/Qwen3.8-27B-W8A8}"
PORT="${LLM_PORT:-8000}"
RUNTIME="/mnt/workspace/runtime"
MODELS_ROOT="/mnt/workspace/models"
API_KEY_FILE="$RUNTIME/llm-api-key.txt"
CONTAINER="llm-qwen38"
TP="${LLM_TP:-0}"
MAX_LEN="${LLM_MAX_LEN:-32768}"
QUANT="${QUANT:-ascend}"

MODEL_BASENAME="$(printf '%s' "$MODEL_ID" | awk -F/ '{print $NF}')"
MODEL_HOST_DIR="$MODELS_ROOT/llm/$MODEL_BASENAME"
MODEL_CTR_DIR="/workspace/models/llm/$MODEL_BASENAME"

# ---------- 公共：token ----------
ensure_token() {
    if [ -n "${LLM_API_KEY:-}" ]; then
        printf '%s' "$LLM_API_KEY"
        return
    fi
    if [ -s "$API_KEY_FILE" ]; then
        cat "$API_KEY_FILE"
        return
    fi
    mkdir -p "$RUNTIME"
    local k
    k="$(openssl rand -hex 24 2>/dev/null || head -c 24 /dev/urandom | od -An -tx1 | tr -d ' \n')"
    printf '%s' "$k" > "$API_KEY_FILE"
    chmod 600 "$API_KEY_FILE"
    printf '%s' "$k"
}

# ---------- 设备清单（按 /dev/davinci* 实际数量动态生成） ----------
device_args() {
    local args=() d
    for d in /dev/davinci[0-9]*; do
        [ -e "$d" ] && args+=(--device "$d")
    done
    for d in /dev/davinci_manager /dev/devmm_svm /dev/hisi_hdc; do
        [ -e "$d" ] && args+=(--device "$d")
    done
    printf '%s\n' "${args[@]}"
}

do_pull() {
    command -v docker >/dev/null 2>&1 || { echo "!! 未安装 docker"; exit 1; }
    echo "拉取镜像: $IMAGE"
    if docker pull "$IMAGE"; then
        return 0
    fi
    # 国内 quay.io 拉不动时回退代理镜像（去掉版本号前缀 v）
    local alt=""
    case "$IMAGE" in
        quay.io/ascend/vllm-ascend:v*) alt="m.daocloud.io/quay.ascend/vllm-ascend.${IMAGE##*:v}" ;;
    esac
    if [ -n "$alt" ]; then
        echo "!! 直连失败，回退代理镜像: $alt"
        docker pull "$alt"
        IMAGE="$alt"
    else
        exit 1
    fi
}

do_run() {
    command -v docker >/dev/null 2>&1 || { echo "!! 未安装 docker"; exit 1; }
    [ -d "$MODEL_HOST_DIR" ] || { echo "!! 模型目录不存在: $MODEL_HOST_DIR（先用宿主机 modelscope 下载）"; exit 1; }

    local key; key="$(ensure_token)"
    echo "API token: ${key:0:6}…（完整值 $API_KEY_FILE）"

    # TP 自适应
    local ndev
    ndev=$(ls -d /dev/davinci[0-9]* 2>/dev/null | wc -l)
    [ "$ndev" -lt 1 ] && { echo "!! 未发现 NPU 设备"; exit 1; }
    [ "$TP" -lt 1 ] && TP="$ndev"
    echo "NPU 设备: $ndev  tensor-parallel-size=$TP  max-model-len=$MAX_LEN  quant=$QUANT"

    docker rm -f "$CONTAINER" >/dev/null 2>&1 || true

    local quant_args=()
    [ "$QUANT" != "none" ] && quant_args=(--quantization "$QUANT")

    # 驱动与工具挂载按昇腾官方文档；模型目录挂进容器
    mapfile -t devs < <(device_args | grep -v '^$')
    echo "启动容器 $CONTAINER …"
    docker run -d --name "$CONTAINER" --nethost --shm-size=16g \
        "${devs[@]}" \
        -v /usr/local/dcmi:/usr/local/dcmi \
        -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
        -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
        -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
        -v /etc/ascend_install.info:/etc/ascend_install.info \
        -v "$MODELS_ROOT":/workspace/models \
        -v "$RUNTIME":/workspace/runtime \
        "$IMAGE" \
        vllm serve "$MODEL_CTR_DIR" \
            --host 0.0.0.0 --port "$PORT" \
            --served-model-name "$MODEL_ID" \
            --api-key "$key" \
            --tensor-parallel-size "$TP" \
            --max-model-len "$MAX_LEN" \
            --max-num-batched-tokens 8192 \
            --max-num-seqs 32 \
            --block-size 128 \
            --dtype auto \
            --gpu-memory-utilization 0.90 \
            --trust-remote-code \
            --enable-chunked-prefill \
            "${quant_args[@]}"

    echo "容器已启动。查看日志: bash scripts/deploy_llm_docker.sh logs"
    echo "探活:     bash scripts/deploy_llm_docker.sh status"
    echo "停止:     bash scripts/deploy_llm_docker.sh stop"
}

do_logs() {
    docker logs -f --tail 100 "$CONTAINER"
}

do_status() {
    local code
    code=$(curl -s -o /dev/null -w '%{http_code}' \
        -H "Authorization: Bearer $(ensure_token)" \
        "http://127.0.0.1:${PORT}/v1/models" || echo 000)
    case "$code" in
        200) echo "服务正常: http://127.0.0.1:$PORT/v1/models → 200（token 鉴权通过）" ;;
        401) echo "服务在线但鉴权失败（401）" ;;
        000) echo "服务未响应：容器可能仍在加载模型（首次加载权重数十秒~数分钟），或未启动" ;;
        *)   echo "服务返回 HTTP $code" ;;
    esac
    docker ps --filter "name=$CONTAINER" --format '容器状态: {{.Status}}' || true
}

do_stop() {
    docker rm -f "$CONTAINER" && echo "容器已停止并删除"
}

case "${1:-run}" in
    pull)   do_pull ;;
    run)    do_run ;;
    logs)   do_logs ;;
    status) do_status ;;
    stop)   do_stop ;;
    *)
        sed -n '/^# 用法:/,/^set -euo/p' "$0" | head -25
        exit 1
        ;;
esac

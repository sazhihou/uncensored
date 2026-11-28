#!/usr/bin/env bash
# Qwen3.8 LLM API 冒烟测试（token 鉴权 + 一次真实对话，仅访问本机回环地址）
# 用法: bash scripts/test_llm_api.sh ["你的提问"]
# 环境变量: LLM_PORT(默认 8000)  LLM_API_KEY(默认读 /mnt/workspace/runtime/llm-api-key.txt)
set -euo pipefail

PORT="${LLM_PORT:-8000}"
KEY_FILE="/mnt/workspace/runtime/llm-api-key.txt"
API_KEY="${LLM_API_KEY:-$(cat "$KEY_FILE" 2>/dev/null || echo "")}"
BASE="http://127.0.0.1:${PORT}"   # 仅本机回环，无外部请求

[ -n "$API_KEY" ] || { echo "!! 未取得 token：设 LLM_API_KEY 或确保 $KEY_FILE 存在"; exit 1; }

echo "== 1) 无 token 应被拒（预期 401） =="
code=$(curl -s -o /dev/null -w '%{http_code}' "$BASE/v1/models" || echo 000)
echo "HTTP $code $([ "$code" = "401" ] && echo '✓ 鉴权生效' || echo '（200=未开鉴权 / 000=服务未启动）')"

echo "== 2) 携 token 拉模型列表（预期 200） =="
code=$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $API_KEY" "$BASE/v1/models" || echo 000)
echo "HTTP $code $([ "$code" = "200" ] && echo '✓ token 有效' || echo '（401=token 不符 / 000=服务未启动）')"
[ "$code" = "200" ] || exit 1

MODEL=$(curl -s -H "Authorization: Bearer $API_KEY" "$BASE/v1/models" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
echo "模型: $MODEL"

echo "== 3) 真实对话（关闭思考模式，快速短答） =="
Q="${1:-用一句话说明什么是大模型推理服务}"
curl -s -H "Authorization: Bearer $API_KEY" -H "Content-Type: application/json" \
  "$BASE/v1/chat/completions" -d "$(python3 -c '
import json, sys
print(json.dumps({
    "model": sys.argv[1],
    "messages": [{"role": "user", "content": sys.argv[2]}],
    "max_tokens": 200,
    "chat_template_kwargs": {"enable_thinking": False},
}))' "$MODEL" "$Q")" | python3 -c '
import json, sys
d = json.load(sys.stdin)
if "choices" in d:
    print("回答:", d["choices"][0]["message"]["content"].strip())
    u = d.get("usage", {})
    print(f"tokens: prompt={u.get(\"prompt_tokens\")} completion={u.get(\"completion_tokens\")}")
else:
    print("!! 异常响应:", json.dumps(d, ensure_ascii=False)[:300]); sys.exit(1)
'
echo "冒烟测试完成。"

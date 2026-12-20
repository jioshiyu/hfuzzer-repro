# -*- coding: utf-8 -*-
"""HFuzzer 复现用的统一 LLM 调用层（纯标准库，无需 pip 安装任何依赖）。

设计要点
--------
1. **默认关闭 Qwen3 的思考模式**（`enable_thinking=False`）。实测 qwen3.7-flash 回两个字
   也会吃掉 8 个 reasoning token，不关会让输出膨胀 3~4 倍，成本与截断逻辑全部失真。
2. **用 `max_completion_tokens` 控上限**（`max_tokens` 在部分模型上不生效），并对
   `finish_reason == "length"` 的响应打 `truncated` 标记——截断轮次不能计入幻觉统计。
3. **错误三分类**，替代论文 `Tool.py` 里 6 处 `while(1)`：
     - quota_exhausted  余额/额度耗尽        → 立即放弃，不重试
     - content_filter   平台内容审核拦截     → 不重试，单独统计
     - transient        限流/超时/5xx        → 指数退避重试
4. **每次调用记一条账**（tokens、耗时、估算费用）落到 ledger.jsonl，方便复盘成本。

用法
----
    from hfuzzer_llm import LLM
    llm = LLM(model="qwen3-coder-flash")
    r = llm.chat([{"role": "user", "content": "..."}], max_tokens=1200)
    print(r["text"], r["truncated"], r["cost"])

命令行自检：
    python hfuzzer_llm.py            # 三个模型各打一次最小调用并打印对账
"""

import json
import os
import random
import re
import ssl
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime

try:  # Windows 控制台默认 GBK，打印 ¥ 会炸
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

# ---- 配置全部走环境变量，代码里不留机器相关路径 ----
#   PUNIQ_BASE_URL      OpenAI 兼容端点（默认留空 → 必须显式提供）
#   PUNIQ_API_KEY       优先于 ALIYUN_BAILIAN_API_KEY
#   PUNIQ_CRED_FILE     可选：从 YAML 里读 key（个人环境用，公开仓库不需要）
DEFAULT_BASE = os.environ.get("PUNIQ_BASE_URL", "").rstrip("/")
CRED_FILE = os.environ.get("PUNIQ_CRED_FILE", "")
LEDGER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ledger.jsonl")

# 元 / 百万 token。**以阿里云账单为准**，这里只是估算用；改价只需改这张表。
PRICES = {
    "qwen3.7-flash": {"in": 2.0, "out": 4.0},
    "qwen3-coder-flash": {"in": 2.0, "out": 4.0},
    "qwen3.7-text-embedding-flash": {"in": 0.05, "out": 0.0},
    "deepseek-v4.1-flash": {"in": 1.0, "out": 4.0},
    "vanchin/deepseek-v3": {"in": 2.0, "out": 8.0},  # 走现金，不进代金券
    "siliconflow/deepseek-v3.2": {"in": 2.0, "out": 3.0},
}
THINKING_MODELS = re.compile(r"^(qwen3|deepseek-v4\.1)", re.I)  # 需要显式关思考的模型
# 注：deepseek-v4.1-flash 默认输出大量 reasoning token，把代码挤掉；
# 若该端点不接受 enable_thinking，chat() 会在 400 后自动去掉该参数重试。


def load_api_key(env="ALIYUN_BAILIAN_API_KEY"):
    """取 key 的优先级：
       1) PUNIQ_API_KEY  2) ALIYUN_BAILIAN_API_KEY  3) PUNIQ_CRED_FILE 指向的 YAML。
    公开仓库里不留任何机器相关路径。"""
    for name in ("PUNIQ_API_KEY", env):
        if os.environ.get(name):
            return os.environ[name]
    if CRED_FILE and os.path.exists(CRED_FILE):
        with open(CRED_FILE, encoding="utf-8") as f:
            for line in f:
                m = re.match(r"\s*([A-Z0-9_]+)\s*:\s*(\S.*?)\s*$", line)
                if m and m.group(1) in (env, "PUNIQ_API_KEY"):
                    return m.group(2).strip().strip('"').strip("'")
    return None


def _ctx():
    c = ssl.create_default_context()
    c.check_hostname = False
    c.verify_mode = ssl.CERT_NONE
    return c


def classify_error(http_code, body):
    """把 HTTP 错误压成可处理的类型。

    2026-11-07 实测：三方直供（vanchin/deepseek-v3）会间歇性返回
        400 {"ErrorCode":"Forbidden","ErrorMessage":"AccessKey:xxx IS UNAVAILABLE"}
        400 "The product is not activated"
    这两类是**供应商侧故障**，不是参数错误，应该重试而不是放弃。
    """
    b = (body or "").lower()
    if "is unavailable" in b or "accesskey" in b or "not activated" in b:
        return "provider_outage"
    if http_code in (401, 403):
        return "auth"
    if "datainspectionfailed" in b or "inappropriate" in b or "content" in b and "filter" in b:
        return "content_filter"
    if http_code == 429:
        # 智谱的 1113 = 余额不足；百炼的 429 一般是限流
        if "1113" in b or "余额不足" in body or "quota" in b or "balance" in b:
            return "quota_exhausted"
        return "transient"
    if http_code == 402 or "insufficient" in b or "arrearage" in b:
        return "quota_exhausted"
    if http_code and 500 <= http_code < 600:
        return "transient"
    if http_code in (408, 409, 425) or "timeout" in b:
        return "transient"
    if http_code == 400:
        return "bad_request"
    return "unknown"


class LLM:
    def __init__(self, model, base_url=None, api_key=None, ledger=LEDGER,
                 timeout=180, max_attempts=3, verbose=True):
        self.model = model
        self.base_url = (base_url or DEFAULT_BASE).rstrip("/")
        self.api_key = api_key or load_api_key()
        if not self.base_url:
            raise SystemExit(
                "缺少端点配置：请设置环境变量 PUNIQ_BASE_URL，例如\n"
                "  PowerShell: $env:PUNIQ_BASE_URL='https://<your-endpoint>/compatible-mode/v1'\n"
                "  Bash:       export PUNIQ_BASE_URL='https://<your-endpoint>/compatible-mode/v1'")
        if not self.api_key:
            raise SystemExit(
                "找不到 API key：请设置 PUNIQ_API_KEY（或 ALIYUN_BAILIAN_API_KEY）环境变量，\n"
                "或用 PUNIQ_CRED_FILE 指向一个含 `PUNIQ_API_KEY: sk-...` 的 YAML 文件。")
        self.ledger = ledger
        self.timeout = timeout
        self.max_attempts = max_attempts
        self.verbose = verbose
        self._drop_params = set()   # 400 之后记住哪些参数不能用
        self.cost_total = 0.0
        self.calls = 0
        self.errors = {}

    # ---------- 内部 ----------
    def _price(self, pin, pout):
        p = PRICES.get(self.model)
        if not p:
            return 0.0
        return pin * p["in"] / 1e6 + pout * p["out"] / 1e6

    def _log(self, rec):
        rec["ts"] = datetime.now().isoformat(timespec="seconds")
        rec["model"] = self.model
        with open(self.ledger, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def _post(self, payload):
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=body,
            headers={
                "Authorization": "Bearer " + self.api_key,
                "Content-Type": "application/json",
                "User-Agent": "hfuzzer-calib/1.0",
            },
        )
        return urllib.request.urlopen(req, context=_ctx(), timeout=self.timeout).read()

    # ---------- 对外 ----------
    def chat(self, messages, max_tokens=1200, temperature=0.7,
             purpose="general", disable_thinking=True, expect_json=False):
        payload = {
            "model": self.model,
            "messages": messages,
            "max_completion_tokens": max_tokens,
            "temperature": temperature,
        }
        if disable_thinking and THINKING_MODELS.search(self.model) \
                and "enable_thinking" not in self._drop_params:
            payload["enable_thinking"] = False

        last_err = None
        for attempt in range(1, self.max_attempts + 1):
            t0 = time.time()
            try:
                raw = self._post(payload)
                j = json.loads(raw.decode("utf-8", "replace"))
                dt = time.time() - t0
                ch = j["choices"][0]
                usage = j.get("usage") or {}
                pin = usage.get("prompt_tokens", 0) or 0
                pout = usage.get("completion_tokens", 0) or 0
                reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0
                cost = self._price(pin, pout)
                self.cost_total += cost
                self.calls += 1
                rec = {
                    "purpose": purpose,
                    "in": pin,
                    "out": pout,
                    "reasoning": reasoning,
                    "latency_s": round(dt, 1),
                    "cost_cny": round(cost, 6),
                    "finish": ch.get("finish_reason"),
                    "served_model": j.get("model"),
                    "attempt": attempt,
                }
                self._log(rec)
                text = ch["message"].get("content") or ""
                return {
                    "ok": True,
                    "text": text,
                    "finish": ch.get("finish_reason"),
                    "truncated": ch.get("finish_reason") == "length",
                    "reasoning_tokens": reasoning,
                    "in": pin, "out": pout,
                    "latency": dt,
                    "cost": cost,
                    "served_model": j.get("model"),
                }
            except urllib.error.HTTPError as e:
                dt = time.time() - t0
                try:
                    body = e.read().decode("utf-8", "replace")
                except Exception:
                    body = ""
                kind = classify_error(e.code, body)
                self.errors[kind] = self.errors.get(kind, 0) + 1
                self._log({"purpose": purpose, "error": kind, "http": e.code,
                           "body": body[:300], "latency_s": round(dt, 1)})
                # 参数不被接受 → 去掉它重试一次
                if kind == "bad_request" and "enable_thinking" in body:
                    self._drop_params.add("enable_thinking")
                    payload.pop("enable_thinking", None)
                    continue
                if kind == "provider_outage":
                    last_err = (kind, e.code, body[:120])
                elif kind in ("quota_exhausted", "auth", "content_filter", "bad_request"):
                    return {"ok": False, "error": kind, "http": e.code,
                            "body": body[:500], "in": 0, "out": 0, "cost": 0.0,
                            "truncated": False, "text": ""}
                else:
                    last_err = (kind, e.code, body[:300])
            except Exception as e:  # 超时 / 连接重置
                dt = time.time() - t0
                kind = classify_error(None, str(e))
                if kind == "unknown":
                    kind = "transient"
                self.errors[kind] = self.errors.get(kind, 0) + 1
                self._log({"purpose": purpose, "error": kind, "body": str(e)[:300],
                           "latency_s": round(dt, 1)})
                last_err = (kind, None, str(e)[:300])

            if attempt < self.max_attempts:
                # 供应商故障退避长一些，避免把 40 轮全烧在同一个故障窗口里
                base = 8.0 if (last_err and last_err[0] == "provider_outage") else 1.5
                backoff = (2 ** (attempt - 1)) * base + random.random()
                if self.verbose:
                    print("  [retry %d/%d] %s，%.1fs 后重试" % (attempt, self.max_attempts, last_err, backoff))
                time.sleep(backoff)

        return {"ok": False, "error": "retry_exhausted", "detail": str(last_err),
                "in": 0, "out": 0, "cost": 0.0, "truncated": False, "text": ""}

    def embed(self, texts, purpose="embed"):
        payload = {"model": self.model, "input": texts}
        t0 = time.time()
        try:
            raw = self._post_embed(payload)
            j = json.loads(raw.decode("utf-8", "replace"))
            usage = j.get("usage") or {}
            pin = usage.get("total_tokens") or usage.get("prompt_tokens") or 0
            cost = self._price(pin, 0)
            self.cost_total += cost
            self.calls += 1
            self._log({"purpose": purpose, "in": pin, "out": 0,
                       "latency_s": round(time.time() - t0, 1), "cost_cny": round(cost, 6)})
            return {"ok": True, "vectors": [d["embedding"] for d in j["data"]], "cost": cost}
        except Exception as e:
            self._log({"purpose": purpose, "error": "embed_failed", "body": str(e)[:300]})
            return {"ok": False, "error": str(e)[:300]}

    def _post_embed(self, payload):
        req = urllib.request.Request(
            self.base_url + "/embeddings",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": "Bearer " + self.api_key,
                     "Content-Type": "application/json"},
        )
        return urllib.request.urlopen(req, context=_ctx(), timeout=self.timeout).read()

    def summary(self):
        return {"model": self.model, "calls": self.calls,
                "cost_cny": round(self.cost_total, 6), "errors": dict(self.errors)}


if __name__ == "__main__":
    MODELS = ["qwen3-coder-flash", "qwen3.7-flash", "deepseek-v4.1-flash"]
    for m in MODELS:
        llm = LLM(model=m)
        r = llm.chat([{"role": "user", "content": "Output exactly: OK"}], max_tokens=32, purpose="selftest")
        print("\n%-24s ok=%-5s in=%-4s out=%-4s reasoning=%-3s finish=%-6s %.1fs  ¥%.6f"
              % (m, r["ok"], r.get("in"), r.get("out"), r.get("reasoning_tokens"),
                 r.get("finish"), r.get("latency", 0), r.get("cost", 0)))
        if r["ok"]:
            print("   text=%r" % r["text"][:60])
        else:
            print("   error=%s %s" % (r.get("error"), str(r.get("body"))[:160]))
        print("   summary=", llm.summary())

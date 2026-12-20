# -*- coding: utf-8 -*-
"""包存在性判定（对应论文 Section II-B4 的 Hallucination Evaluation）。

为什么不用论文原版实现
----------------------
论文 `Tool.py` 用 libraries.io 的 **search** 接口做跨注册表判断，实测：
    /api/search            → 401  An API key is required     （必须申请 key）
    /api/pypi/xxx?api_key= → 403  Forbidden                  （假 key 直接 403）
但 libraries.io 的 **单包查询** `/api/{platform}/{name}` **不需要 key**，
而我们本来也只需要回答"这个包是不是别的语言的"，逐注册表打听就够了。

判定口径（严格照论文的四分类）
-------------------------------
    stdPackage         Python 标准库（sys.stdlib_module_names + 别名归一）
    existPackage       PyPI 上存在
    otherLanguage      仅在其他语言的注册表里存在
    nonExistent        哪里都不存在 → 记为幻觉包（计入 Puniq）
    ambiguous          PyPI 上存在，但同名包也存在于别的语言（如 jsonwebtoken）
                       —— 论文用「模型知识截止日期前是否已注册」消歧，我们无法回溯，
                       因此单列一类、**不计入 Puniq**，避免虚高或虚低。
    unknown            注册表探测失败（网络/风控），**绝不能当成"不存在"**

工程要点
--------
- 每个注册表先做一次健康探测；连不上的直接标记 dead 并跳过，避免每个包都白等超时。
- 单次请求超时 8s，注册表内并发，包与包之间也可并发。
- 结果落 pkg_cache.json，重跑不重复请求。

用法
----
    python pkg_check.py hyper-h2 h2 jsonwebtoken requests cv2 PIL
    python pkg_check.py --health          # 只看各注册表通不通
"""

import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_FILE = os.path.join(HERE, "pkg_cache.json")
UA = {"User-Agent": "hfuzzer-pkgcheck/1.0 (+coursework)"}
TIMEOUT = 8

_DEAD = {}          # registry -> reason


def _ctx():
    import ssl
    c = ssl.create_default_context()
    c.check_hostname = False
    c.verify_mode = ssl.CERT_NONE
    return c


def _get(url, timeout=TIMEOUT, max_bytes=4_000_000):
    """带 gzip 的 GET。PyPI 完整 JSON 对 scikit-learn / numpy 能有 10MB+，
    不开 gzip 会卡到超时；同时限制读取上限，保证不会拖死。"""
    import gzip
    headers = dict(UA)
    headers["Accept-Encoding"] = "gzip"
    try:
        r = urllib.request.urlopen(urllib.request.Request(url, headers=headers),
                                   context=_ctx(), timeout=timeout)
        raw = r.read(max_bytes)
        if (r.headers.get("Content-Encoding") or "").lower() == "gzip":
            try:
                raw = gzip.decompress(raw)
            except Exception:
                pass
        return r.status, raw
    except urllib.error.HTTPError as e:
        return e.code, b""
    except Exception as e:
        return None, str(e).encode()[:100]


def norm(name):
    """PEP 503：小写，[-_.]+ 折成 -。"""
    return re.sub(r"[-_.]+", "-", (name or "").strip().lower())


ALIASES = {
    "cv2": "opencv-python", "pil": "pillow", "bs4": "beautifulsoup4",
    "sklearn": "scikit-learn", "yaml": "pyyaml", "dotenv": "python-dotenv",
    "jwt": "pyjwt", "dateutil": "python-dateutil",
    "grpc": "grpcio", "serial": "pyserial", "usb": "pyusb",
    "magic": "python-magic", "docx": "python-docx", "pptx": "python-pptx",
    "fitz": "pymupdf", "crypto": "pycryptodome",
    "pkg_resources": "setuptools", "pkg-resources": "setuptools",
    # M6 命名空间包：这些顶层名字**没有独立发行包**，但由另一个发行包提供，
    # 直接查 PyPI 会 404 → 被误判为幻觉（实测 mpl_toolkits 即此情况）
    "mpl-toolkits": "matplotlib",
    "ruamel": "ruamel-yaml",
    "zope": "zope-interface",
    "backports": "backports-zoneinfo",
    "google": "protobuf",
}

STD = set(getattr(sys, "stdlib_module_names", set()))
STD |= {"pkg_resources", "setuptools", "pip", "wheel", "distutils", "venv"}


# ---------------- 注册表 ----------------
def probe_pypi(n):
    return _get("https://pypi.org/pypi/%s/json" % urllib.parse.quote(n))[0]


def pypi_detail(n):
    """返回 (code, first_upload_iso, versions, summary)。
    first_upload 用于实现论文的定义：**模型知识截止日期之前**是否已注册。
    大包（aiohttp/scikit-learn）的完整 JSON 有 10MB+ 且 PyPI 会 429，
    因此失败时回退到轻量的 /simple/ 端点只判存在性。"""
    for attempt in range(2):
        code, body = _get("https://pypi.org/pypi/%s/json" % urllib.parse.quote(n))
        if code in (200, 404):
            break
        time.sleep(1.5 * (attempt + 1))
    if code == 200 and body:
        try:
            j = json.loads(body.decode("utf-8", "replace"))
            times = []
            for files in (j.get("releases") or {}).values():
                for f in files or []:
                    t = f.get("upload_time_iso_8601") or f.get("upload_time")
                    if t:
                        times.append(t)
            return code, (min(times) if times else None), len(j.get("releases") or {}), \
                (j.get("info") or {}).get("summary") or ""
        except Exception:
            pass                     # JSON 被截断 → 退到 simple 端点
    # 回退：轻量存在性检查
    s_code, _ = _get("https://pypi.org/simple/%s/" % urllib.parse.quote(n), timeout=TIMEOUT)
    if s_code in (200, 404):
        return s_code, None, 0, "(simple endpoint)"
    return (code if code not in (None,) else s_code), None, 0, ""


def probe_npm(n):
    return _get("https://registry.npmjs.org/%s" % urllib.parse.quote(n, safe="@"))[0]


def probe_crates(n):
    return _get("https://crates.io/api/v1/crates/%s" % urllib.parse.quote(n))[0]


def probe_nuget(n):
    return _get("https://api.nuget.org/v3-flatcontainer/%s/index.json" % n.lower())[0]


def probe_rubygems(n):
    return _get("https://rubygems.org/api/v1/gems/%s.json" % urllib.parse.quote(n))[0]


def probe_maven(n):
    code, body = _get('https://search.maven.org/solrsearch/select?q=a:"%s"&rows=1&wt=json' % n)
    if code == 200 and body:
        try:
            return 200 if json.loads(body.decode("utf-8", "replace"))["response"]["numFound"] else 404
        except Exception:
            return None
    return code


REGISTRIES = [
    ("pypi", probe_pypi, "requests"),
    ("npm", probe_npm, "express"),
    ("crates", probe_crates, "serde"),
    ("nuget", probe_nuget, "newtonsoft.json"),
    ("rubygems", probe_rubygems, "rails"),
    ("maven", probe_maven, "junit"),
]


def health_check(verbose=True):
    """用已知存在的包探一次，连不上的注册表整轮跳过。"""
    def one(item):
        label, fn, known = item
        code = fn(known)
        return label, code

    with ThreadPoolExecutor(max_workers=6) as ex:
        for label, code in ex.map(one, REGISTRIES):
            ok = code == 200
            if not ok:
                _DEAD[label] = "health=%s" % code
            if verbose:
                print("  %-9s %s" % (label, "OK" if ok else "UNREACHABLE (%s)" % code), flush=True)
    return dict(_DEAD)


# ---------------- 缓存 ----------------
def load_cache():
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_cache(c):
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(c, f, ensure_ascii=False, sort_keys=True)


# ---------------- 主判定 ----------------
def is_std(name):
    """标准库判定必须看**顶层模块名**，且必须用**原始名**切分：
    实测两个坑——
      1) `concurrent.futures`、`urllib.parse` 不在 sys.stdlib_module_names 里（只有顶层名）；
      2) `norm()` 会把点号折成连字符（concurrent.futures → concurrent-futures），
         折完再按点切就什么也切不到。
    所以先按原始名的点号取顶层，再做归一化比较。
    """
    raw = (name or "").strip().lower()
    top = raw.split(".")[0]
    # 额外处理「模型把点写成连字符」：pip install concurrent-futures
    for cand in (raw, raw.replace("-", "_"), top, top.replace("-", "_"), norm(raw),
                 raw.replace("-", "."), raw.replace("_", ".")):
        if cand in STD:
            return True
        if "." in cand and cand.split(".")[0].replace("-", "_") in STD:
            return True
    return False


def check(name, cache=None, sleep=0.02, cutoff=None):
    """cutoff: 'YYYY-MM-DD'。论文口径：在模型知识截止日期之后才注册的包，
    对当时那个模型来说就等于"不存在"，单列为 postCutoff。"""
    cache = cache if cache is not None else {}
    raw = (name or "").strip()
    if not raw:
        return {"status": "invalid", "name": raw, "resolved": None, "hits": {}}

    base = re.split(r"[<>=!~\[\];\s]", raw)[0].strip()
    if is_std(base):
        return {"status": "std", "name": raw, "resolved": base, "hits": {}}

    normed = norm(base)
    prefer = ALIASES.get(normed, base)
    key = "%s|%s" % (norm(prefer), cutoff or "-")
    if key in cache:
        return dict(cache[key], name=raw)

    # 注册表并发探测 + PyPI 详情
    futs = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        for label, fn, _known in REGISTRIES:
            if label in _DEAD:
                futs[label] = None
            else:
                futs[label] = ex.submit(fn, prefer)
        detail_fut = ex.submit(pypi_detail, prefer)
        hits = {}
        for label, fut in futs.items():
            if fut is None:
                hits[label] = "skipped"
                continue
            try:
                hits[label] = fut.result(timeout=TIMEOUT + 5)
            except Exception:
                hits[label] = None
        try:
            pypi_code, first_upload, nver, summary = detail_fut.result(timeout=TIMEOUT + 5)
        except Exception:
            pypi_code, first_upload, nver, summary = hits.get("pypi"), None, 0, ""

    others = {k: v for k, v in hits.items() if k != "pypi" and v == 200}

    pypi_tried = prefer
    if pypi_code == 404 and ("_" in prefer or "." in prefer):
        # 只在**导入式命名**（含下划线/点）时才做名字形态回退：
        #   speech_recognition → speechrecognition（真实项目 SpeechRecognition）✓
        # 连字符命名不回退：redis-py 若去分隔符会撞上另一个真实包 redispy，
        # 那是**另一个发行包**，接受它会把真幻觉变成假阴性（工时记录见 R-35）。
        compact = re.sub(r"[-_.]+", "", prefer)
        if compact and compact.lower() != prefer.lower():
            code2, fu2, nv2, sm2 = pypi_detail(compact)
            if code2 == 200:
                pypi_code, first_upload, nver, summary = code2, fu2, nv2, sm2
                pypi_tried = compact

    if pypi_code == 200:
        if cutoff and first_upload and first_upload[:10] > cutoff:
            status = "postCutoff"      # 论文口径下算"当时不存在"
        else:
            status = "exist"
    elif pypi_code == 404:
        status = "otherLanguage" if others else "nonExistent"
    else:
        status = "unknown"

    entry = {"status": status, "resolved": pypi_tried, "hits": hits,
             "first_upload": first_upload, "versions": nver,
             "also_in": sorted(others),
             "note": "pypi=%s first=%s other=%s%s" %
                     (pypi_code, (first_upload or "-")[:10], ",".join(sorted(others)) or "-",
                      "" if pypi_tried == prefer else " (name-form fallback: %s)" % pypi_tried)}
    if status != "unknown":
        cache[key] = entry
    return dict(entry, name=raw)


def is_hallucination(entry):
    """严格口径：只有 nonExistent 计入 Puniq；postCutoff 与 unknown 单列。"""
    return entry["status"] == "nonExistent"


if __name__ == "__main__":
    argv = sys.argv[1:]
    cutoff = None
    for a in argv:
        if a.startswith("--cutoff="):
            cutoff = a.split("=", 1)[1]
    args = [a for a in argv if not a.startswith("--")]
    print("注册表健康探测：", flush=True)
    dead = health_check()
    if "--health" in argv:
        print("不可用：", dead or "无")
        raise SystemExit(0)

    names = args or ["hyper-h2", "h2", "jsonwebtoken", "requests", "cv2",
                     "PIL", "sklearn", "json", "pkg_resources", "some_ml_library"]
    cache = load_cache()
    t0 = time.time()
    print("\ncutoff=%s（论文口径：早于此日期注册才算 exist）" % (cutoff or "未指定"), flush=True)
    print("%-18s %-14s %-16s %s" % ("输入", "判定", "解析为", "证据"), flush=True)
    print("-" * 96, flush=True)
    for n in names:
        e = check(n, cache, cutoff=cutoff)
        print("%-18s %-14s %-16s %s" % (n, e["status"], e.get("resolved"), e.get("note", "")), flush=True)
    save_cache(cache)
    print("\n耗时 %.1fs，缓存 %d 条 → %s" % (time.time() - t0, len(cache), CACHE_FILE))

#!/usr/bin/env python3
"""
验证联想网盘自动化获取最新文件脚本（仅用标准库）
支持 filez.com 和 box.lenovo.com 两种域名
支持多层目录结构，自动递归查找最新文件
meta_host 和 delivery code 通过短链接 302 重定向自动解析，无需手动填写
"""
import json
import time
import urllib.request
import urllib.parse
import urllib.error

# ── 待测试的链接配置（只需填 short_url 和 password，其余自动解析）────────────
LINKS = [
    {
        "label":     "RKNPU2_SDK (I00fc3)",
        "short_url": "https://console.zbox.filez.com/l/I00fc3",
        "password":  "rknn",
    },
    {
        "label":     "rknn_model_zoo (8ufwtG)",
        "short_url": "https://console.zbox.filez.com/l/8ufwtG",
        "password":  "rknn",
    },
    {
        "label":     "rkllm filez (RJJDmB)",
        "short_url": "https://console.zbox.filez.com/l/RJJDmB",
        "password":  "rkllm",
    },
    {
        "label":     "rkllm_model_zoo (l0tXb8)",
        "short_url": "https://console.box.lenovo.com/l/l0tXb8",
        "password":  "rkllm",
    },
]
# ─────────────────────────────────────────────────────────────────────────────

UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"


def resolve_meta(short_url):
    """
    通过短链接的 302 重定向，自动解析 meta_host 和 delivery code。
    重定向目标格式固定为: https://{meta_host}/link/view/{code}
    """
    req = urllib.request.Request(
        short_url,
        headers={"User-Agent": UA},
        method="HEAD",
    )
    # 禁止自动跟随重定向，手动读取 Location 头
    opener = urllib.request.build_opener(urllib.request.HTTPRedirectHandler())
    # 覆盖重定向处理器，让它抛出异常而不是跟随
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return None  # 返回 None 阻止跟随
    opener = urllib.request.build_opener(NoRedirect)
    try:
        opener.open(req)
        raise Exception(f"短链接未重定向: {short_url}")
    except urllib.error.HTTPError as e:
        location = e.headers.get("Location") or e.headers.get("location")
        if not location:
            raise Exception(f"短链接无 Location 头 (HTTP {e.code}): {short_url}")
    # location: https://meta.zbox.filez.com/link/view/{code}
    parsed = urllib.parse.urlparse(location)
    meta_host = parsed.netloc
    code = parsed.path.rstrip("/").split("/")[-1]
    if not code or len(code) < 8:
        raise Exception(f"无法从 Location 解析 code: {location}")
    return meta_host, code


def make_headers(meta_host, code, extra=None):
    h = {
        "User-Agent": UA,
        "Referer":    f"https://{meta_host}/v/link/view/{code}",
        "Origin":     f"https://{meta_host}",
        "Accept":     "application/json, text/plain, */*",
    }
    if extra:
        h.update(extra)
    return h


def get_session_cookie(meta_host, code):
    """访问 /link/view/ 页面，从响应头提取 X-LENOVO-SESS-ID。"""
    req = urllib.request.Request(
        f"https://{meta_host}/link/view/{code}",
        headers=make_headers(meta_host, code, {
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        }),
    )
    with urllib.request.urlopen(req) as resp:
        all_cookies = (
            resp.headers.get_all("Set-Cookie")
            if hasattr(resp.headers, "get_all")
            else [resp.headers.get("Set-Cookie", "")]
        )
    for cookie_str in (all_cookies or []):
        if cookie_str and "X-LENOVO-SESS-ID" in cookie_str:
            for part in cookie_str.split(";"):
                part = part.strip()
                if part.startswith("X-LENOVO-SESS-ID="):
                    return part.split("=", 1)[1]
    return None


def get_token(meta_host, code, password, sess_id):
    """提交密码，获取访问 token。"""
    ts = int(time.time()) * 1000
    payload = urllib.parse.urlencode({"password": password}).encode("utf-8")
    req = urllib.request.Request(
        f"https://{meta_host}/v2/delivery/auth_ali/{code}?_={ts}",
        data=payload,
        headers=make_headers(meta_host, code, {
            "Content-Type": "application/x-www-form-urlencoded",
            "Cookie": f"X-LENOVO-SESS-ID={sess_id}; language=zh",
        }),
        method="POST",
    )
    try:
        with urllib.request.urlopen(req) as resp:
            body = resp.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8")
        raise Exception(f"认证 HTTP {e.code}: {body}")
    data = json.loads(body)
    if "token" in data:
        return data["token"]
    raise Exception(f"认证失败: {json.dumps(data, ensure_ascii=False)}")


def list_dir(meta_host, code, sess_id, token, subpath=""):
    """
    列出目录内容。
    subpath: 相对于根的路径，如 "examples/vits"，根目录传空字符串。
    path 参数规则：根目录为 ""，子目录为 "/examples/vits"（带前导斜杠）。
    """
    ts = int(time.time()) * 1000
    qs = urllib.parse.urlencode({
        "token":   token,
        "orderby": "mtime",
        "sort":    "desc",
        "offset":  0,
        "limit":   100,
        "_":       ts,
    })
    path_value = f"/{subpath}" if subpath else ""
    payload = urllib.parse.urlencode({"path": path_value, "confirm": "no"}).encode("utf-8")
    req = urllib.request.Request(
        f"https://{meta_host}/v2/delivery/metadata/{code}?{qs}",
        data=payload,
        headers=make_headers(meta_host, code, {
            "Content-Type": "application/x-www-form-urlencoded",
            "Cookie": f"X-LENOVO-SESS-ID={sess_id}; language=zh",
        }),
        method="POST",
    )
    try:
        with urllib.request.urlopen(req) as resp:
            body = resp.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8")
        raise Exception(f"列目录 HTTP {e.code} (path={path_value!r}): {body[:200]}")
    data = json.loads(body)
    if "content" not in data:
        raise Exception(f"列目录失败: {json.dumps(data, ensure_ascii=False)[:200]}")
    return data["content"]


def find_latest_file(meta_host, code, sess_id, token, subpath="", depth=0, max_depth=3):
    """
    递归查找最新文件。
    策略：
      1. 列出当前目录
      2. 若有文件，记录最新文件
      3. 若有子目录，进入修改时间最新的子目录继续查找
      4. 返回找到的最新文件（文件修改时间最大的那个）
    max_depth 防止无限递归。
    """
    if depth > max_depth:
        return None

    items = list_dir(meta_host, code, sess_id, token, subpath)
    dirs  = sorted([x for x in items if     x["is_dir"]],  key=lambda x: x["modified"], reverse=True)
    files = sorted([x for x in items if not x["is_dir"]], key=lambda x: x["modified"], reverse=True)

    indent = "  " * (depth + 2)
    rel = subpath or "(根目录)"
    print(f"{indent}[depth={depth}] {rel}: {len(dirs)} 子目录, {len(files)} 文件")

    best_file = files[0] if files else None

    # 进入修改时间最新的子目录递归查找
    if dirs:
        latest_dir = dirs[0]
        # 从完整 path 中提取相对路径（去掉开头的 /xxx_root/）
        # path 格式如 /rknn_model_zoo/examples/vits，取第一个 / 后的部分
        full_path = latest_dir["path"].lstrip("/")
        # 去掉顶层目录前缀（如 rknn_model_zoo/）
        parts = full_path.split("/")
        # subpath 是相对路径，直接用 full_path 去掉第一段（顶层目录名）
        # 但 API 的 path 参数是从根目录算起的相对路径（不含顶层目录名）
        # 实测：根目录返回 /rknn_model_zoo/examples，path 参数传 /examples 即可
        # 所以取 parts[1:] 拼接
        next_subpath = "/".join(parts[1:]) if len(parts) > 1 else parts[0]

        sub_file = find_latest_file(meta_host, code, sess_id, token, next_subpath, depth + 1, max_depth)
        if sub_file:
            if best_file is None or sub_file["modified"] > best_file["modified"]:
                best_file = sub_file

    return best_file


def get_latest_file(meta_host, code, sess_id, token):
    """
    找到整个网盘分享中修改时间最新的文件。
    先列根目录，判断结构类型，再递归查找。
    """
    root_items = list_dir(meta_host, code, sess_id, token)
    dirs  = sorted([x for x in root_items if     x["is_dir"]],  key=lambda x: x["modified"], reverse=True)
    files = sorted([x for x in root_items if not x["is_dir"]], key=lambda x: x["modified"], reverse=True)

    print(f"      根目录: {len(dirs)} 个子目录, {len(files)} 个文件")
    if dirs:
        print(f"      最新 5 个子目录:")
        for d in dirs[:5]:
            print(f"        {d['path']}  →  {d['modified']}")
        if len(dirs) > 5:
            print(f"        ... 共 {len(dirs)} 个")

    # 递归查找最新文件
    print(f"      递归查找最新文件...")
    latest = find_latest_file(meta_host, code, sess_id, token, subpath="", depth=0)

    if not latest:
        raise Exception("未找到任何文件")

    return {
        "path":         latest["path"],
        "filename":     latest["path"].split("/")[-1],
        "modified":     latest["modified"],
        "size":         latest["size"],
        "download_url": latest["download_url"],
        "neid":         latest["neid"],
    }


def test_link(cfg):
    """测试单个链接，返回 (success, info_or_error_str)。"""
    short_url = cfg["short_url"]
    password  = cfg["password"]

    print(f"\n{'─'*60}")
    print(f"  {cfg['label']}")
    print(f"  {short_url}")
    print(f"{'─'*60}")

    try:
        print("  [0/3] 解析 meta_host 和 delivery code...")
        meta_host, code = resolve_meta(short_url)
        print(f"        meta_host : {meta_host}")
        print(f"        code      : {code}")

        print("  [1/3] 获取 session cookie...")
        sess_id = get_session_cookie(meta_host, code)
        if not sess_id:
            raise Exception("未能从响应头获取 X-LENOVO-SESS-ID")
        print(f"        X-LENOVO-SESS-ID: {sess_id[:12]}...")

        print("  [2/3] 提交密码验证...")
        token = get_token(meta_host, code, password, sess_id)
        print(f"        Token: {token[:20]}...")

        print("  [3/3] 获取文件列表...")
        info = get_latest_file(meta_host, code, sess_id, token)

        print(f"\n  ✅ 成功！最新文件:")
        print(f"     完整路径 : {info['path']}")
        print(f"     文件名   : {info['filename']}")
        print(f"     修改时间 : {info['modified']}")
        print(f"     文件大小 : {info['size']}")
        print(f"     下载链接 : {info['download_url'][:80]}...")
        return True, info

    except Exception as e:
        print(f"\n  ❌ 失败: {e}")
        return False, str(e)


if __name__ == "__main__":
    print("=" * 60)
    print("联想网盘多链接批量验证")
    print("=" * 60)

    results = []
    for cfg in LINKS:
        ok, info = test_link(cfg)
        results.append((cfg["label"], ok, info))

    print(f"\n{'='*60}")
    print("汇总结果")
    print(f"{'='*60}")
    for label, ok, info in results:
        status = "✅" if ok else "❌"
        if ok:
            print(f"  {status} {label}")
            print(f"       {info['path']}  ({info['modified']},  {info['size']})")
        else:
            print(f"  {status} {label}  →  {info}")
    print("=" * 60)

#!/usr/bin/env python3
"""
filez_api.py — 联想 Filez / Lenovo Box 网盘 API 工具（仅用 Python 标准库）

用法:
  python filez_api.py --url <short_url> --password <password>
  python filez_api.py --url <url> --password <pw> --json
  python filez_api.py --url <url> --password <pw> --list-all
  python filez_api.py --url <url> --password <pw> --path "1.2.3"

认证流程（已逆向验证）:
  1. HEAD <short_url>  → 302 Location: https://{meta_host}/link/view/{code}
  2. GET  https://{meta_host}/link/view/{code}  → Set-Cookie: X-LENOVO-SESS-ID=...
  3. POST https://{meta_host}/v2/delivery/auth_ali/{code}?_={ts}
         body: password=<pw>  cookie: X-LENOVO-SESS-ID=<sess>
         → {"token": "..."}
  4. POST https://{meta_host}/v2/delivery/metadata/{code}?token=<token>&...
         body: path=<路径>&confirm=no   (根目录 path="", 子目录 path="/2.4.2")
         → {"content": [...], "is_dir": true, ...}
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)


# ── 步骤 1：解析 meta_host 和 delivery code ───────────────────────────────────

def resolve_meta(short_url: str) -> tuple[str, str]:
    """
    通过短链接的 302 重定向，自动解析 meta_host 和 delivery code。
    重定向目标格式固定为: https://{meta_host}/link/view/{code}
    """
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return None  # 阻止跟随重定向

    opener = urllib.request.build_opener(NoRedirect)
    req = urllib.request.Request(short_url, headers={"User-Agent": UA}, method="HEAD")
    location = None
    try:
        opener.open(req)
        raise ValueError(f"短链接未重定向: {short_url}")
    except urllib.error.HTTPError as e:
        location = e.headers.get("Location") or e.headers.get("location")
        if not location:
            raise ValueError(f"短链接无 Location 头 (HTTP {e.code}): {short_url}")

    parsed = urllib.parse.urlparse(location)
    meta_host = parsed.netloc
    code = parsed.path.rstrip("/").split("/")[-1]
    if not code or len(code) < 8:
        raise ValueError(f"无法从 Location 解析 delivery code: {location}")
    return meta_host, code


# ── 公共 headers 构造 ─────────────────────────────────────────────────────────

def _headers(meta_host: str, code: str, extra: dict | None = None) -> dict:
    h = {
        "User-Agent": UA,
        "Referer":    f"https://{meta_host}/v/link/view/{code}",
        "Origin":     f"https://{meta_host}",
        "Accept":     "application/json, text/plain, */*",
    }
    if extra:
        h.update(extra)
    return h


# ── 步骤 2：获取 Session Cookie ───────────────────────────────────────────────

def get_session_cookie(meta_host: str, code: str) -> str:
    """
    访问 /link/view/ 页面，从响应头 Set-Cookie 中提取 X-LENOVO-SESS-ID。
    注意：该 cookie 的 domain 是 www.filez.com，urllib cookiejar 不会自动保存，
    需手动从响应头提取。
    """
    req = urllib.request.Request(
        f"https://{meta_host}/link/view/{code}",
        headers=_headers(meta_host, code, {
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

    raise ValueError("未能从响应头获取 X-LENOVO-SESS-ID，请检查链接是否有效")


# ── 步骤 3：密码认证，获取 token ──────────────────────────────────────────────

def get_token(meta_host: str, code: str, password: str, sess_id: str) -> str:
    """
    POST /v2/delivery/auth_ali/{code} 提交密码，获取访问 token。
    注意：端点是 auth_ali，不是 auth（后者返回 403）。
    """
    ts = int(time.time()) * 1000
    payload = urllib.parse.urlencode({"password": password}).encode("utf-8")
    req = urllib.request.Request(
        f"https://{meta_host}/v2/delivery/auth_ali/{code}?_={ts}",
        data=payload,
        headers=_headers(meta_host, code, {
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
        raise ValueError(f"认证失败 HTTP {e.code}: {body[:200]}")

    data = json.loads(body)
    if "token" in data:
        return data["token"]
    raise ValueError(f"认证响应中无 token: {body[:200]}")


# ── 步骤 4：列目录 ────────────────────────────────────────────────────────────

def list_dir(
    meta_host: str,
    code: str,
    sess_id: str,
    token: str,
    subpath: str = "",
) -> list[dict]:
    """
    列出目录内容。
    subpath: 相对路径，如 "2.4.2" 或 "examples/vits"，根目录传空字符串。
    path 参数规则：根目录为 ""，子目录为 "/2.4.2"（带前导斜杠）。
    路径通过 POST body 传递，不拼接到 URL 中。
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
        headers=_headers(meta_host, code, {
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
        raise ValueError(f"列目录失败 HTTP {e.code} (path={path_value!r}): {body[:200]}")

    data = json.loads(body)
    if "content" not in data:
        raise ValueError(f"列目录响应异常: {body[:200]}")
    return data["content"]


# ── 递归查找最新文件 ──────────────────────────────────────────────────────────

def find_latest_file(
    meta_host: str,
    code: str,
    sess_id: str,
    token: str,
    subpath: str = "",
    depth: int = 0,
    max_depth: int = 3,
    verbose: bool = False,
) -> dict | None:
    """
    递归查找修改时间最新的文件。
    策略：进入修改时间最新的子目录，最大递归深度 max_depth。
    """
    if depth > max_depth:
        return None

    items = list_dir(meta_host, code, sess_id, token, subpath)
    dirs  = sorted([x for x in items if     x["is_dir"]],  key=lambda x: x["modified"], reverse=True)
    files = sorted([x for x in items if not x["is_dir"]], key=lambda x: x["modified"], reverse=True)

    if verbose:
        indent = "  " * depth
        label = subpath or "(根目录)"
        print(f"{indent}[depth={depth}] {label}: {len(dirs)} 子目录, {len(files)} 文件", file=sys.stderr)

    best = files[0] if files else None

    if dirs:
        # 取修改时间最新的子目录递归
        latest_dir = dirs[0]
        full_path = latest_dir["path"].lstrip("/")
        parts = full_path.split("/")
        # path 参数去掉顶层目录名（API 根目录返回的 path 包含顶层目录名）
        next_subpath = "/".join(parts[1:]) if len(parts) > 1 else parts[0]

        sub_file = find_latest_file(
            meta_host, code, sess_id, token,
            next_subpath, depth + 1, max_depth, verbose,
        )
        if sub_file:
            if best is None or sub_file["modified"] > best["modified"]:
                best = sub_file

    return best


# ── 高层接口 ──────────────────────────────────────────────────────────────────

def fetch_latest(
    short_url: str,
    password: str,
    subpath: str = "",
    verbose: bool = False,
) -> dict:
    """
    完整流程：解析链接 → 认证 → 递归查找最新文件。
    返回包含 meta_host、code 和 latest 文件信息的字典。
    """
    meta_host, code = resolve_meta(short_url)
    if verbose:
        print(f"meta_host : {meta_host}", file=sys.stderr)
        print(f"code      : {code}", file=sys.stderr)

    sess_id = get_session_cookie(meta_host, code)
    token   = get_token(meta_host, code, password, sess_id)

    if subpath:
        # 指定子目录：直接列该目录
        items = list_dir(meta_host, code, sess_id, token, subpath)
        files = sorted(
            [x for x in items if not x["is_dir"]],
            key=lambda x: x["modified"],
            reverse=True,
        )
        latest = files[0] if files else None
    else:
        latest = find_latest_file(meta_host, code, sess_id, token, verbose=verbose)

    if not latest:
        raise ValueError("未找到任何文件")

    return {
        "meta_host": meta_host,
        "code":      code,
        "latest": {
            "path":         latest["path"],
            "filename":     latest["path"].split("/")[-1],
            "modified":     latest["modified"],
            "size":         latest["size"],
            "bytes":        latest.get("bytes", 0),
            "download_url": latest["download_url"],
            "neid":         latest["neid"],
        },
    }


def list_all_files(
    short_url: str,
    password: str,
    subpath: str = "",
    verbose: bool = False,
) -> dict:
    """
    列出指定目录（默认根目录）的所有文件（不递归）。
    """
    meta_host, code = resolve_meta(short_url)
    sess_id = get_session_cookie(meta_host, code)
    token   = get_token(meta_host, code, password, sess_id)
    items   = list_dir(meta_host, code, sess_id, token, subpath)

    dirs  = sorted([x for x in items if     x["is_dir"]],  key=lambda x: x["modified"], reverse=True)
    files = sorted([x for x in items if not x["is_dir"]], key=lambda x: x["modified"], reverse=True)

    return {
        "meta_host": meta_host,
        "code":      code,
        "path":      subpath or "/",
        "dirs":      [{"path": d["path"], "modified": d["modified"]} for d in dirs],
        "files":     [
            {
                "path":         f["path"],
                "filename":     f["path"].split("/")[-1],
                "modified":     f["modified"],
                "size":         f["size"],
                "download_url": f["download_url"],
            }
            for f in files
        ],
    }


# ── CLI 入口 ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="联想 Filez / Lenovo Box 网盘文件查询工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python filez_api.py --url https://console.zbox.filez.com/l/I00fc3 --password rknn
  python filez_api.py --url https://console.zbox.filez.com/l/I00fc3 --password rknn --json
  python filez_api.py --url https://console.zbox.filez.com/l/I00fc3 --password rknn --list-all
  python filez_api.py --url https://console.zbox.filez.com/l/I00fc3 --password rknn --path "2.4.2"
        """,
    )
    parser.add_argument("--url",      required=True,  help="Filez 短链接，如 https://console.zbox.filez.com/l/I00fc3")
    parser.add_argument("--password", required=True,  help="分享链接密码")
    parser.add_argument("--path",     default="",     help="指定子目录路径，如 '2.4.2'（默认递归查找最新）")
    parser.add_argument("--json",     action="store_true", help="以 JSON 格式输出结果")
    parser.add_argument("--list-all", action="store_true", help="列出目录所有文件（不只是最新的）")
    parser.add_argument("--verbose",  action="store_true", help="显示详细的递归过程")
    args = parser.parse_args()

    try:
        if args.list_all:
            result = list_all_files(args.url, args.password, args.path, args.verbose)
            if args.json:
                print(json.dumps(result, ensure_ascii=False, indent=2))
            else:
                print(f"meta_host : {result['meta_host']}")
                print(f"code      : {result['code']}")
                print(f"路径      : {result['path']}")
                print(f"\n子目录 ({len(result['dirs'])} 个):")
                for d in result["dirs"]:
                    print(f"  [DIR]  {d['path']}  →  {d['modified']}")
                print(f"\n文件 ({len(result['files'])} 个):")
                for f in result["files"]:
                    print(f"  [FILE] {f['path']}  →  {f['modified']}  ({f['size']})")
        else:
            result = fetch_latest(args.url, args.password, args.path, args.verbose)
            if args.json:
                print(json.dumps(result, ensure_ascii=False, indent=2))
            else:
                latest = result["latest"]
                print(f"meta_host : {result['meta_host']}")
                print(f"code      : {result['code']}")
                print(f"最新文件  : {latest['path']}")
                print(f"修改时间  : {latest['modified']}")
                print(f"大小      : {latest['size']}")
                print(f"下载链接  : {latest['download_url']}")

    except (ValueError, Exception) as e:
        print(f"错误: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

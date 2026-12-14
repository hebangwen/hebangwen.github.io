# -*- coding: utf-8 -*-
# 两张图共用的绘图原语。只有四档颜色，没有圆角、阴影、渐变。
import hashlib, json, math, os, re, subprocess

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "source", "images", "qwen4")
INK, MUT, HAIR, SIG = "#6b767b", "#8f9a9f", "#c3cbce", "#2e83c4"
WASH = "#748086"  # 只作半透明底色用，不直接描边
SANS = "'PingFang SC','Hiragino Sans GB','Noto Sans SC',system-ui,sans-serif"
MONO = "'IBM Plex Mono',ui-monospace,Menlo,monospace"


def n(v):
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def t(x, y, s, size=9.5, fill=INK, anchor="start", w="400", fam=SANS):
    return (f'<text x="{n(x)}" y="{n(y)}" font-family="{fam}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}" font-weight="{w}">{esc(s)}</text>')


def rule(x1, y1, x2, y2, c=HAIR, sw=1, dash=None, op=1):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    o = f' opacity="{op}"' if op != 1 else ""
    return (f'<line x1="{n(x1)}" y1="{n(y1)}" x2="{n(x2)}" y2="{n(y2)}" '
            f'stroke="{c}" stroke-width="{sw}"{o}{d}/>')


def rect(x, y, w, h, c="none", fill=None, op=0, sw=1, dash=None):
    """fill 给颜色 + op 给不透明度；c 是描边色。"""
    f = f' fill="{fill}" fill-opacity="{op}"' if fill else ' fill="none"'
    st = f' stroke="{c}" stroke-width="{sw}"' if c != "none" else ""
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<rect x="{n(x)}" y="{n(y)}" width="{n(w)}" height="{n(h)}"{st}{f}{d}/>'


def box(x, y, w, h, label=None, size=9.5, c=HAIR, fill=None, op=0, dash=None,
        weight="400", color=INK, fam=SANS):
    out = rect(x, y, w, h, c, fill, op, 1, dash)
    if label:
        out += t(x + w / 2, y + h / 2 + size * 0.36, label, size, color, "middle", weight, fam)
    return out


def arw(x1, y1, x2, y2, c=MUT, dash=None, sw=1, head=3.4):
    dx, dy = x2 - x1, y2 - y1
    L = math.hypot(dx, dy) or 1
    ux, uy = dx / L, dy / L
    px, py = -uy, ux
    ax, ay = x2 - ux * head + px * head, y2 - uy * head + py * head
    bx, by = x2 - ux * head - px * head, y2 - uy * head - py * head
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<line x1="{n(x1)}" y1="{n(y1)}" x2="{n(x2)}" y2="{n(y2)}" stroke="{c}" stroke-width="{sw}"{d}/>'
            f'<path d="M{n(ax)},{n(ay)} L{n(x2)},{n(y2)} L{n(bx)},{n(by)}" fill="none" stroke="{c}" stroke-width="{sw}"/>')


def plus(x, y, r=6.5):
    k = r * 0.5
    return (f'<circle cx="{n(x)}" cy="{n(y)}" r="{r}" fill="none" stroke="{HAIR}"/>'
            + rule(x - k, y, x + k, y, MUT, 1) + rule(x, y - k, x, y + k, MUT, 1))


def dotfield(x, y, cols, rows, pw, ph, cw, ch, pid, picked=(), fill=HAIR, op=0.65, sel=SIG):
    """cols×rows 的点阵：底用 <pattern> 平铺，被选中的格子单独画。返回 (defs, body)。"""
    defs = (f'<pattern id="{pid}" width="{n(pw)}" height="{n(ph)}" patternUnits="userSpaceOnUse">'
            f'<rect width="{n(cw)}" height="{n(ch)}" fill="{fill}" opacity="{op}"/></pattern>')
    body = f'<rect x="{n(x)}" y="{n(y)}" width="{n(cols*pw)}" height="{n(rows*ph)}" fill="url(#{pid})"/>'
    for r, c in sorted(picked):
        body += rect(x + c * pw, y + r * ph, cw, ch, "none", sel, 1)
    return defs, body


def svg(w, h, body, title, defs=""):
    d = f"<defs>{defs}</defs>" if defs else ""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img">'
            f'<title>{esc(title)}</title>{d}{"".join(body)}</svg>\n')


def save(name, s):
    p = os.path.join(OUT, name)
    open(p, "w").write(s)
    print("ok", name, len(s.encode()), "bytes")


# ---------- TeX 公式：MathJax → 自包含 SVG 片段（字形是 <path>，不依赖字体）
TEX_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools", "tex2svg")
TEX_CACHE = os.path.join(TEX_DIR, "cache.json")
_cache = None
_tex_n = 0


def _tex_raw(src):
    """按内容哈希缓存；未命中时才起 node。"""
    global _cache
    if _cache is None:
        _cache = json.load(open(TEX_CACHE)) if os.path.exists(TEX_CACHE) else {}
    k = hashlib.sha1(src.encode()).hexdigest()
    if k not in _cache:
        if not os.path.isdir(os.path.join(TEX_DIR, "node_modules")):
            raise SystemExit("缺依赖：cd tools/tex2svg && npm install（node 22）")
        out = subprocess.check_output(["node", "tex2svg.mjs", json.dumps([src])], cwd=TEX_DIR)
        _cache[k] = json.loads(out)[0]
        json.dump(_cache, open(TEX_CACHE, "w"), ensure_ascii=False)
    return _cache[k]


def tex(x, y, src, size=10, fill=INK, anchor="start"):
    """在基线 (x, y) 处放一条公式，size 相当于正文字号。返回 (svg 片段, 宽度)。
    公式里只放符号，中文请留在 <text>：MathJax 的 TeX 字体没有 CJK 字形。"""
    global _tex_n
    _tex_n += 1
    raw = _tex_raw(src)
    vb = [float(v) for v in re.search(r'viewBox="([^"]+)"', raw).group(1).split()]
    inner = re.search(r"<svg[^>]*>(.*)</svg>", raw, re.S).group(1)
    inner = (inner.replace("currentColor", fill).replace("MJX-", f"t{_tex_n}-")
             .replace("xlink:href", "href"))
    inner = re.sub(r' data-[a-z-]+="[^"]*"', "", inner)
    k = size / 1000
    w, h = vb[2] * k, vb[3] * k
    x0 = x - (w / 2 if anchor == "middle" else w if anchor == "end" else 0)
    return (f'<svg x="{n(x0)}" y="{n(y + vb[1] * k)}" width="{n(w)}" height="{n(h)}" '
            f'viewBox="{n(vb[0])} {n(vb[1])} {n(vb[2])} {n(vb[3])}" overflow="visible">{inner}</svg>'), w

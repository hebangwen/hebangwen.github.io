# AGENTS.md

Hexo 7.3 + Butterfly 5.5.4 的中文技术博客。视觉层是自己重写的，主题只当骨架用。源站放在 `main`，GitHub Actions 构建后把产物推到 `v2`，Pages 从 `v2` 发布；统计服务是独立的 Cloudflare Worker。

## 目录

| 路径 | 作用 |
| --- | --- |
| `.github/workflows/deploy.yml` | 推 `main` 触发：`npm ci` → `hexo generate` → 把 `public/` 推到 `v2` |
| `_config.yml` | 站点信息、permalink；没有 deploy 段，部署在 Actions 里 |
| `_config.butterfly.yml` | 主题配置，静态资源注入在 `inject` 段 |
| `source/css/` | `fonts.css` → `site.css` → `hero.css`，加载顺序有依赖 |
| `source/js/` | `hero.js` 首页刊头、`index-list.js` 按月分组、`pv.js` 访问量、`post.js` 文章页，全部从 `inject.bottom` 引入 |
| `source/fonts/` | 自托管的拉丁子集（Newsreader、IBM Plex Mono），中文走系统字族 |
| `themes/butterfly/` | 主题本体，5.5.4 的本地副本（含改过的模板），不是 submodule |
| `tools/figs/` | 文章配图的生成脚本（Python）：`_kit.py` 原语、`_insets.py` 放大块、各图的入口脚本 |
| `tools/tex2svg/` | 图里的 TeX 公式：MathJax 转自包含 SVG，`cache.json` 按内容缓存 |
| `cloudflare/pv-worker/` | 自建 PV 统计：Worker + D1，与站点分开部署 |
| `.agents/skills/` | 本仓库自带的 skill：`humanizer` 管行文（见「行文」一节） |
| `.deploy_git/` | 旧 hexo-deployer-git 的工作副本，已弃用，可删，不进仓库 |

## 常用命令

```bash
# 本地预览（必须用 localhost，见陷阱 12）
npx hexo server -p 4000        # http://localhost:4000

# 构建检查（node 22，clean 每次都要跑）
npx hexo clean && npx hexo generate

# 发布：推 main，Actions 构建后写 v2（见陷阱 1）
git push origin main

# 统计服务
cd cloudflare/pv-worker
npx wrangler deploy                                   # 发布 Worker
npx wrangler d1 execute blog-views --remote --file=./schema.sql
npx wrangler d1 execute blog-views --remote --json --command "SELECT ..."
```

## 仓库

`main` 只放源文件，`v2` 只放构建产物（Actions 写，不要手改）。仓库里不存 token：Cloudflare 的凭据留在本机（`wrangler login` 写的 `~/.wrangler`，或环境变量 `CLOUDFLARE_API_TOKEN`），`cloudflare/pv-worker/.wrangler/` 和 `.dev.vars` 在 `.gitignore` 里；Actions 推 `v2` 只用仓库自带的 `GITHUB_TOKEN`，不需要另配 secret。

Pages 的发布源固定在 `v2`（root）。仓库默认分支可以设成 `main` 方便查看源文件，但别把 Pages 源指到 `main`。

文章的更新时间写在 frontmatter 的 `updated:`（没有就用发布日期），不要依赖文件 mtime：`actions/checkout` 出来的 mtime 是构建时间，靠它会让每次部署都把全部文章标成「今天更新」。`_config.yml` 的 `timezone` 固定成 `Asia/Shanghai`，CI 跑在 UTC 也不会把日期挪 8 小时。

构建时区也会改 permalink：Hexo 按 frontmatter 的 `timezone` 解析日期，却按构建机的本地时区拼路径。workflow 里设了 `TZ=Asia/Shanghai`；在别的时区手动构建要带上同样的环境变量，否则 0 点到 8 点发布的文章会落到前一天。

## 已知陷阱

以下每一条都是实际踩过的，不是假设。

### 部署链路

1. **发布只有 push `main` 一条链路。** 以前本地 `hexo deploy` 会带上 `public/` 的增量缓存，改了 Markdown 也可能把旧文件原样推上去；现在 Actions 每次都在干净环境里 `hexo clean && hexo generate`，这个问题随之消失。`v2` 是生成产物，不要手改、不要在 `v2` 上提交，也不要再跑 `hexo deploy`（`deploy` 段和 `hexo-deployer-git` 都已移除）。推完约一两分钟生效。
2. **GitHub Pages 有 CDN 缓存。** 部署完立刻验证，无参数 URL 可能还是旧内容。验证时带 `?v=时间戳` 绕过，或等一两分钟。用 `agent-browser --session <新名字>` 也能避开本地浏览器缓存。
3. **inject 里的静态资源带 `?v=YYYYMMDD`。** 改完 `source/css` 或 `source/js` 要把版本号一起改，否则访客继续用缓存里的旧文件。曾经因为这一点，一份有 bug 的 `pv.js` 在线上多活了十几分钟。

### Butterfly 的结构

4. **`full_page` 类不只首页有。** 归档、标签、分类页的 `#page-header` 同样带这个类，按它判断首页会把刊头的入场动画灌进内页。首页判定用 `#recent-posts` 存不存在，`hero.js` 确认后给 `body` 加 `is-home`，刊头样式锁在这个类下；脚本没跑时只剩背景图和标题。
5. **标签页和分类页要用 `type:`，不是 `layout:`。** 写成 `layout: tags` 会回退到通用的 page 模板，渲染出一片空白。
6. **文章页侧栏不渲染 `card-webinfo`。** 模板里它只在非 post 分支输出，别指望在文章页显示站点总量。
7. **`.toc-child` 的展开由主题脚本控制。** 用 `display: none` 砍目录层级会把折叠逻辑一起弄坏，最后只剩顶层的几条。
8. **`.tag-cloud-list a` 的尺寸和背景是内联样式。** 想改成无胶囊的纯文字，必须 `!important`，否则压不住。
9. **正文不用再写一级标题。** 页头已经用大字显示 `title`，`site.css` 里隐藏了 `#article-container > h1:first-of-type`。小节从 `##` 开始，编号交给目录自动生成，手写「第一部分」「1.1」会和目录编号叠成三层。

### 统计服务

10. **`site_daily` 的 day 必须按 `Asia/Shanghai` 取。** 用 `toISOString().slice(0,10)` 拿到的是 UTC 日期，中国访客的「今日」要等到早上 8 点才翻篇。写入和查询都走 `siteDay()`。
11. **`card-webinfo` 是 `pv.js` 的挂载点。** 站点访问量靠 `.card-webinfo .webinfo` 找容器，把它 `display: none` 等于关掉统计显示，而请求和缓存照常进行，排查时容易被误导。
12. **`ALLOWED_ORIGINS` 只放行了 `http://localhost:4000`。** 用 `127.0.0.1:4000` 预览会被 CORS 拦掉，`/stats` 拿不到数据，症状和「统计坏了」一模一样。
13. **全站 PV 和文章 PV 是两套表。** `page_views`/`page_daily` 记所有页面，`views`/`daily` 只记文章。`/hit` 靠请求体里的 `type: "post"` 区分，传错会让列表页混进文章排行。

### 前端脚本

14. **`pv.js` 的 `ensureSlot()` 是文章页阅读数的槽位。** 改写上报逻辑时容易把它连带删掉，删了会在 `initPageView()` 里静默抛错，阅读数消失但页面其他部分正常，很难注意到。
15. **首页刊头与年月分组在客户端加，模板里没有。** `hero.js` 拆标题、画点云、做滚动让位，`index-list.js` 给 `#recent-posts` 插入按月分组头；模板只输出 `#site-info` 和平铺的文章列表。没有 JS 时页面退成一列未分组的索引，内容照常可读。改这两个脚本要同步 `_config.butterfly.yml` 里对应的 `?v=`。

## 视觉约定

全站没有卡片：不用圆角、阴影、白底分块，层级靠细线、留白和字号。

颜色和字体收敛在 `source/css/site.css` 的 `:root` token 里，暗色是同一套变量的另一组值，新增颜色请走 token，不要在规则里写死。

正文用 `--font-serif`（Newsreader + 宋体），标题与界面用 `--font-sans`（苹方），日期、分类、计数用 `--font-mono`。改字号前先看 `--read-width: 720px` 的正文列宽，超过 80 个字符的英文行长会开始难读。

## 配图（硬要求）

每一篇博客至少配一张图，放在它解释的结构、流程或数据所在的小节旁，纯文字长文读起来太密。图自己画（脚本放 `tools/figs/`，画法见下文）或截图存到 `source/images/<文章短名>/`；`alt` 写完整，图裂掉时读者还能靠 alt 读个大概。

## 行文（每篇都要走）

两条硬要求，写完先过这两关。

**每篇文章都要过 humanizer。** skill 在 `.agents/skills/humanizer/SKILL.md`（`blader/humanizer` v4.0.0），动笔前读一遍，成稿后按它逐条清：成串的「不是 X，而是 Y」对照、单句收尾、三连排比、满篇破折号、「本文只回答…」这类关于文本的叙述、装饰性加粗。清完自查：

- 破折号对齐站内其它文章的量级（每 200 行不超过 10 个），加粗只留真正要读者记住的数字或结论；
- 事实、数字、地址、代码、链接一个字不动，删句前先确认它没承载这些。

**句子保持精简。** 一句话说一件事：

- 删铺垫（「值得注意的是」「换句话说」「也就是说」），删与表格、图重复的步骤叙述——图表已经讲一遍的，正文不再讲一遍；
- 同一件事不要在两处各说一遍，小节开头别复述标题；
- 收尾落在最后一个具体事实上；「边界与讨论」结尾那句更持久的含义要具体到能照着做，不写泛论。

精简不设字数目标，判断标准很简单：某段删掉之后，读者少知道的细节如果为零，它就不该留着。表格、代码块、数字、引用是证据，先删重复的散文，不要先删证据。

加粗有个渲染坑：`**` 包住行内代码、或收尾 `**` 紧跟中文句号时会原样输出。写完在生成后的页面里 `grep -c '\*\*'` 应为 0（陷阱 20）。

## 论文解读的写法

- **开头只写一段**：论文做什么、最强的一个数字、为什么值得读，一句话带过核心机制。不写「这不是……」式的转折铺垫段。
- **结构默认走**：背景与问题 → 方法 → 实验结果 → 真机/应用 → 边界与讨论 → 参考链接。方法是算法叙事；口径、超参、与 baseline 的差异全部归实验的「设置与口径」，不散在方法里。
- **背景先让读者认同问题值得解决**，再谈方案；黑盒先行再逐层打开，每张图只讲一件事，图后紧跟一两句（学 Jay Alammar）。
- **公式三件套**：先一句「它在算什么」，再给公式，再拆符号与对应的算法步骤。`$$` 下标一律 `\_{`（陷阱 16）。
- **实验结果正经写**：设置与口径 → 主结果（表）→ 收益归因/消融（表）→ 公平性陈述。表格为主、注释只解释「为什么」，不把数字拆成散文。
- **自己的话和论文的话分开**：转述用论文口径；个人评价、社区异议单独标注，不混进转述。
- **结尾必须有「边界与讨论」**：评测口径、没做的设定、作者后续计划、社区复现情况，最后给一句这篇文章更持久的含义。

## 排障与逆向类文章的写法

写 `rknn-reduce-sum-to-conv` 时定下来的，同类文章（查 bug、读二进制、版本对比）照此办。

- **只汇报事实和结果，不写过程。** 怎么找到的（`strings` 找不到、扫了哪张表、函数地址与字节数、指令数）不进正文；「我读不出来」「读下来」「调用点算推定」「我猜过」这类话一律删。没查清的事直接写成它的事实状态（如「`L` 的数值随平台而定」），不单开「没读出来的部分」一节。
- **版本只用正式 release。** 不用 `2.4.2a11`、`2.3.3a38`、`2.5.1b0` 这类 alpha/beta 开发版来描述。说「哪一版引入、哪一版修复」时，拿 PyPI / GitHub 上的正式版逐个比对，给出引入问题的版本和能解决问题的最低正式版，并附一张各版证据对照表。
- **算法用示意图，不用表格。** 切分、改写这类算法画成 SVG（脚本放 `tools/figs/`），把层表里的数字标在图上，替掉原来的表格。
- **修复前后用一张示意图对比。** 左右两列画同一段拓扑，带上上游算子（如前面的 4 个 Conv），差异处用强调色或虚线空位标出。
- **Netron 等工具截图收进折叠块。** 用 `<details>`，里面以两列表格并排对比修复前后，截图下方逐项列差异。
- **图要承载信息。** 只是把正文两句话画成两个框的图不放。
- **一节文字太多就拆子章节或删减**，每个子章节只讲一件事。

## 模型架构图

技术文章里的模型图有三种，**不要混着用**：

1. **完整架构图**（`source/images/qwen4/qwen4-arch.svg`）——一张图讲完整个模型，放在「整体架构」一节。这是默认形态。
2. **规格表图**（`source/images/qwen4/qwen4-spec.svg`）——把一张超参表逐行画成图形，替代表格。
3. **章节小图**（`qwen4-qsa.svg`、`qwen4-gdn-qsa.svg`、`qwen4-gr.svg`、`qwen4-ngram.svg`、`qwen4-moe.svg`）——放在对应小节的标题下面，把架构图里的放大块单独拿出来。

小图**只复用放大块，不画新内容**：放大块的代码在 `tools/figs/_insets.py`，架构图和小图都调用它，改一处两边同步。不要另写一套画法，否则两处很快对不上。

改了 `_insets.py` 或 `_kit.py` 之后，`qwen4-arch.py` 和 `qwen4-sections.py` 两个都要重跑，否则两边的 SVG 会不同步。

生成脚本在 `tools/figs/`，改完直接跑：

```bash
python3 tools/figs/qwen4-arch.py     # 完整架构图
python3 tools/figs/qwen4-spec.py     # 规格表图
python3 tools/figs/qwen4-sections.py # 章节小图
```

### 完整架构图的构图（学自 Sebastian Raschka 的 LLM Architecture Gallery）

参考：<https://sebastianraschka.com/blog/2026/llm-architecture-gallery.html>

- **左主干**：`text tokens → embedding → ×N block → final norm → linear → logits` 竖排；重复的 block 用一个大细线框包住，左上角标 `× N block`。
- **block 内部**：RMSNorm → 注意力（按比例切分，如 GDN 3/4、QSA 1/4）→ RMSNorm → MoE；每次相加的位置画 `⊕`。
- **右侧放大块**：每个需要解释的部件一块（注意力、MoE、账本），用**虚线引线**引到主干对应位置，不要跨图另起一张。
- **标注**：尺寸/参数一律用 mono 贴在块的右侧或下方；`262,144`、`2560`、`248,320` 这类数字必须能对上 config。
- **底部一行「资源账」**：总参 / 激活 / KV 增长，一句话讲清代价。

### 画法约定

- 能按比例就按比例（3:1 就用宽度切 3:1，512 就画 512 个点），画不了比例的标数值，**不画假比例**。
- 颜色只用四档：`#6b767b` 墨、`#8f9a9f` 次、`#c3cbce` 线、`#2e83c4` 强调。强调色只给「有代价的地方」（KV、被选中的专家、查表参数）。
- 不用圆角、阴影、渐变、图标；分组靠细线框、对齐和留白。
- 字号 8–15，正文宽 720 时按 1:1 输出，`viewBox` 宽度就写 720。
- 填充用 `fill="#6b767b" fill-opacity="0.22"` 这类半透明墨色，浅色/暗色两种主题都不刺眼——外链 `<img>` 拿不到 CSS 变量，别指望 `currentColor`。
- 逐点阵（如 512 个专家）用 `<pattern>` 平铺 + 单独画被选中的格子，否则文件会从 15KB 涨到 50KB+。

### 图里的公式

`tools/figs/_kit.py` 的 `tex(x, y, src, size, fill, anchor)` 把 TeX 转成 `<path>` 嵌进图里，不依赖字体，外链 `<img>` 也能显示。首次使用先 `cd tools/tex2svg && npm install`（node 22）；之后重新生成图走缓存，不再起 node。

- 公式里只放符号。MathJax 的 TeX 字体没有 CJK 字形，中文留在 `<text>`。
- Node 依赖放在 `tools/tex2svg/`，不要放进 `scripts/`（原因见陷阱 18）。
- 公式的 `size` 当正文字号用，和周围文字保持 8–11。
- `tools/tex2svg/cache.json` 是按公式内容哈希的缓存，别删：删了之后每次生成都要起 node，换一台没装依赖的机器就直接生成不出来。新增或改动公式时它会自动更新。
- MathJax 输出的内部是 `<use xlink:href>`，嵌进别的 SVG 时若丢掉外层 `xmlns:xlink`，会报 `unbound prefix`，图片整张裂开。`tex()` 已统一换成 `href` 并给每条公式的 id 加前缀，不要绕开它手拼 MathJax 的输出。

### 验证图

SVG 被文章用 `<img>` 引入，和直接在浏览器里打开的行为不同（拿不到页面 CSS，也不能引外部字体）。**一律按 `<img>` 的方式渲染来检查**，并先过一遍 XML 解析：

```bash
python3 -c "import xml.dom.minidom as m; m.parse('source/images/qwen4/qwen4-arch.svg')"   # 非法 XML 会让图片整张裂开
echo '<body style="margin:0"><img src="file:///绝对路径/qwen4-arch.svg"></body>' > /tmp/p.html
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless --hide-scrollbars \
  --force-device-scale-factor=2 --window-size=720,<viewBox 高度> --screenshot=/tmp/p.png file:///tmp/p.html
```

`--window-size` 的高度要等于 SVG 的 `viewBox` 高度，否则图会被截断。macOS 的 `qlmanage -t` 会把缩略图裁成方形，只适合看上半部分。

### 踩过的坑

16. **`$$` 公式里的 `}_{` 会被 marked 当成斜体。** 显示公式里的下标一律写 `\_{`，并且在站点里验证渲染，不要只看 markdown 源码。
17. **`hexo` CLI 在 node 22 之外会卡住**（npm 11 默认不跑 `hexo-util` 的 postinstall）。本项目 `.nvmrc` 锁 22，`nvm use` 后再跑 `hexo`。
18. **`scripts/` 下的每个文件都会被 Hexo 当 JS 加载，不止 `.js`。** 把 Python 生成脚本放在 `scripts/figs/` 时，`hexo server` 启动会逐个报 `Script load failed: SyntaxError`（`.py` 和 `__pycache__/*.pyc` 都中招）；`node_modules` 放进去更糟。图的生成脚本放 `tools/figs/`，不要往 `scripts/` 放任何非 Hexo 插件的东西。
19. **后台起的 `hexo server` 不一定杀得干净，验证会被旧进程骗。** `pkill -f "hexo server"` 后端口可能还被 node 子进程占着，新启动报 `Port 4000 has been used`，而 `curl` 仍然返回 200——那是旧进程在响应，不代表改动生效。重启前先 `lsof -nP -iTCP:4000 -sTCP:LISTEN` 确认端口已空，启动后看日志里有 `Hexo is running` 且没有 `ERROR`/`FATAL`，再去 `curl`。
20. **加粗包住行内代码、或收尾 `**` 紧跟中文句号时会原样输出。** 把一段行内代码夹在双星号里，或者写成 `**结论**。` 这样收尾紧跟句号，marked 都不会转成 `<strong>`，页面上直接露出生标记。加粗只包纯文字，后面接空格或逗号；写完在生成后的页面里 `grep -c '\*\*'` 应为 0。

# 基于 Cloudflare 的访问量统计

博客本身是 Hexo 静态站（GitHub Pages），Cloudflare 在这里只承担「计数服务」的角色：
页面照旧从 GitHub Pages 出来，浏览器向一个 Worker 发一次 beacon，Worker 往 D1 里记一笔。

## 一、先选型

| 方案 | 能拿到什么 | 成本 | 适合 |
| --- | --- | --- | --- |
| Cloudflare Web Analytics | 站点 PV/UV、来源、国家、路径、Core Web Vitals，面板查看 | 免费，零代码 | 只想要总览，不需要把数字显示在页面上 |
| **Workers + D1（本仓库实现）** | 每篇文章累计浏览量、按天趋势、Top N，可自由渲染到页面 | 免费额度内 | 想要「阅读 1,234」这种站内展示 |
| Workers Analytics Engine | 明细事件 + SQL API 聚合，写入便宜 | 免费 10 万点/天 | 量大、要按维度切分（来源/设备/地区） |

三者的免费额度（2026-10 官方定价页）：

- Workers：10 万请求/天，单次调用 10ms CPU
- D1：读 500 万行/天，写 10 万行/天，存储 5GB
- Analytics Engine：写入 10 万数据点/天，查询 1 万次/天

个人博客用 Workers + D1 就够，且数据在自己手里，可以随时 SQL 查询。

## 二、这套实现的形状

```
浏览器                       Cloudflare Worker              D1
  |  POST /hit {path}   -->   规范化路径、校验 Origin  -->   views      (path -> total)
  |                           |                              daily      (day, path -> hits)
  |  <-- {views}              |                              site_daily (day -> hits)
  |
  |  GET /views?path=..  -->  先查边缘缓存，未命中再查 D1
  |  GET /stats         -->  站点总量 / 今日 / Top 10
```

文件：

```
cloudflare/pv-worker/
  wrangler.toml      绑定与变量
  schema.sql         D1 建表
  src/index.ts       Worker 本体
  package.json
  tsconfig.json
source/js/pv.js      前端上报与渲染
```

设计上的几个取舍：

- 用 D1 而不是 KV。KV 按 key 读写很便宜，但做不了「按天聚合」和「排行」，而这两个正好是统计最常用的查询。
- 服务端不存 IP、不存 UA。去重放在客户端 `sessionStorage`（同路径 30 分钟一次），既省写入又避开隐私问题。
- 每次上报写 3 条语句（`views` upsert、`daily`、`site_daily`），加上索引开销约 4 行/次。按 10 万行/天算，约 2.5 万 PV/天，个人博客远用不到。真到了瓶颈，删掉 `site_daily` 直接把写入量砍掉四分之一。

## 三、部署

```bash
cd cloudflare/pv-worker
npm install

npx wrangler login
npx wrangler d1 create blog-views
# 把输出的 database_id 填进 wrangler.toml

npx wrangler d1 execute blog-views --remote --file=./schema.sql
npx wrangler deploy
```

部署成功后会拿到形如 `https://blog-pv.<你的子域>.workers.dev` 的地址。

接着改两处配置：

1. `wrangler.toml` 里的 `ALLOWED_ORIGINS` 换成你的站点域名（逗号分隔）。留空表示不校验来源，只建议本机调试时这么干。
2. `source/js/pv.js` 顶部的 `ENDPOINT` 换成上面的 Worker 地址。

改完重新 `hexo g` 即可。没填 `ENDPOINT` 时脚本会直接 return，不产生任何请求。

### 自测

```bash
curl -X POST https://blog-pv.xxx.workers.dev/hit \
  -H 'content-type: application/json' \
  -H 'Origin: https://example.github.io' \
  -d '{"path":"/2026/06/28/hello/"}'

curl 'https://blog-pv.xxx.workers.dev/views?path=/2026/06/28/hello/'
```

## 四、前端显示

`source/js/pv.js` 会在两个位置渲染：

- 文章页的 `#post-meta .meta-secondline` 里插入 `| 阅读: 1,234`
- 侧栏「网站资讯」卡片（`.card-webinfo`）末尾追加 `总访问量` 与 `今日访问`

文章页的上报和读取是一次请求：首次访问 `POST /hit` 直接拿回新计数，30 分钟内重复访问改走 `GET /views`，只读不写。站点总量走 `GET /stats`，按会话缓存 5 分钟，避免每次翻页都打一次 Worker。

侧栏卡片的顺序由 `_config.butterfly.yml` 里 `aside.card_webinfo.sort_order` 决定，想让访问量更靠前可以调这里。

如果要关掉主题自带的 busuanzi（默认开着，会额外请求 `busuanzi.ibruce.info`），在 `_config.butterfly.yml` 里三项都设为 false：

```yaml
busuanzi:
  site_uv: false
  site_pv: false
  page_pv: false
```

## 五、防刷与隐私

Worker 只做了两件最低限度的事：校验来源、拒绝非 HTML 路径（防止有人把 `/css/index.css` 灌进表里）。

要更严一点，在 Cloudflare 面板加一条 WAF Rate Limiting 规则（免费套餐也支持）：

- 路径：`/hit`
- 阈值：单 IP 每分钟 30 次
- 动作：仅记录或限速

再进一步可以校验 `Referer` 必须是自己的域名，但注意浏览器隐私模式下可能不带 `Referer`，会误伤。

隐私方面：不记录 IP、UA、Cookie。如果站点面向欧洲用户，这套实现不需要 cookie banner。

## 六、常查的 SQL

```bash
# 最受欢迎的文章
npx wrangler d1 execute blog-views --remote \
  --command "SELECT path, total FROM views ORDER BY total DESC LIMIT 20"

# 最近 14 天站点趋势
npx wrangler d1 execute blog-views --remote \
  --command "SELECT day, hits FROM site_daily ORDER BY day DESC LIMIT 14"

# 某天的热门页面
npx wrangler d1 execute blog-views --remote \
  --command "SELECT path, hits FROM daily WHERE day = '2026-10-29' ORDER BY hits DESC LIMIT 10"
```

## 七、和 Web Analytics 搭配

两者不冲突，建议一起开：

- **Web Analytics** 管总览（来源、地区、设备、性能），在面板里看，零维护。
- **Workers + D1** 管站内展示（每篇文章的阅读数），数据在自己的库里。

如果还想做 UV，用 Web Analytics 就够了；硬要自己在 D1 里做，需要存访客指纹（哈希后的 IP + UA + 天），写入量翻倍且涉及隐私考量，个人博客不划算。

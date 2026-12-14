# 何榜文

Hexo 7.3 + Butterfly 5.5.4 的中文技术博客，写端侧推理、算子优化和论文细读。线上地址：<https://hebangwen.github.io>。

## 分支分工

| 分支 | 放什么 | 谁写 |
| --- | --- | --- |
| `main` | 站点源文件：配置、Markdown、主题、配图脚本、统计 Worker | 人，`git push` |
| `v2` | `hexo generate` 的产物，GitHub Pages 从这里发布 | GitHub Actions，不要手改 |

`main` 是唯一的源。推上去之后，`.github/workflows/deploy.yml` 会在干净的 Ubuntu 环境里 `npm ci` → `hexo clean && hexo generate`，再把 `public/` 推到 `v2`。PR 只跑构建，不碰 `v2`。

本地没有 `hexo deploy`：`_config.yml` 里已经去掉了 `deploy` 段，`hexo-deployer-git` 也从依赖里移除。两条链路同时写 `v2` 会把历史拧成麻花。

## 本地开发

需要 node 22（见 `.nvmrc`）。别的版本 `hexo` CLI 可能卡住，这是 `hexo-util` 的 postinstall 问题。

```bash
nvm use
npm ci
npx hexo server -p 4000   # http://localhost:4000
```

预览必须用 `localhost`，统计服务的 `ALLOWED_ORIGINS` 只放行了这个来源，`127.0.0.1` 会被 CORS 拦掉。

日期和永久链接按 `Asia/Shanghai` 算。CI 里显式设了 `TZ=Asia/Shanghai`；在别的时区构建时也带上这个环境变量，否则跨零点的文章会被分到前一天。

改完 Markdown 或模板，可以先本地跑一遍构建：

```bash
npx hexo clean && npx hexo generate
```

`public/` 和 `db.json` 是产物，不进仓库。

## 发布

```bash
git add -A
git commit -m "post: ..."
git push origin main
```

Actions 跑完（约一两分钟）线上就更新了。GitHub Pages 前面还有一层 CDN，验证时带 `?v=$(date +%s)` 绕过缓存。

改了 `source/css` 或 `source/js`，记得把 `_config.butterfly.yml` 的 `inject` 段里对应的 `?v=YYYYMMDD` 一起改掉，否则访客继续用缓存里的旧文件。

文章的「更新于」取 frontmatter 的 `updated:`，没写就用发布日期。别依赖文件 mtime——CI 里 checkout 出来的 mtime 是构建时间，每跑一次所有文章都会变成「今天更新」。`_config.yml` 的 timezone 固定为 `Asia/Shanghai`，构建机在 UTC 也不会把日期整体挪 8 小时。

## 密钥放哪

仓库里只有构建输入，没有任何 token：

- Cloudflare 的 OAuth / API token 留在本机（`wrangler login` 写在 `~/.wrangler`，或者环境变量 `CLOUDFLARE_API_TOKEN`），`cloudflare/pv-worker/.wrangler/` 和 `.dev.vars` 已在 `.gitignore` 里。
- Actions 只使用仓库自带的 `GITHUB_TOKEN` 推 `v2`，不需要另外配 secret。
- 旧站 2024 年前手工上传的 `images/`、写作过程的 `evidence-pool/`、`run/` 都不进仓库，详见 `.gitignore`。

## 主题与配图

`themes/butterfly/` 是 Butterfly 5.5.4 的本地副本（上游 commit `749cdf66`），不是 submodule。模板改过 `includes/header/index.pug`、`includes/layout.pug`、`includes/mixins/indexPostUI.pug`、`post.pug`，另加了 `scripts/tag/hint.js`，所以升级主题要手动对比上游，不能直接覆盖。

文章配图用 `tools/figs/` 里的 Python 脚本生成，图的画法和校验方式写在 `AGENTS.md`。统计服务在 `cloudflare/pv-worker/`，单独用 wrangler 部署，和站点发布无关。

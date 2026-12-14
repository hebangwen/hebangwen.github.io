---
name: filez
description: >
  联想 Filez / Lenovo Box 网盘文件自动获取工具，专用于 console.zbox.filez.com
  和 console.box.lenovo.com 两个域名的分享链接。当用户提供这两个域名的短链接
  （格式如 /l/XXXXXX）并想要查询最新文件、获取直接下载链接（用于 wget/curl）
  或监控 SDK 版本更新时使用。支持密码保护链接，自动解析 delivery code，
  递归遍历多层目录，返回最新文件的完整路径、修改时间、大小和直链。
  典型场景：下载 RKNPU2 SDK、RKLLM SDK、rknn_model_zoo 等联想 AI 开发套件。
  不适用于百度网盘、OneDrive、阿里云 OSS 等其他存储服务。
---

# Filez 

自动化获取联想 Filez / Lenovo Box 网盘分享链接中的最新文件信息。

## 使用场景

- 用户提供一个 `console.zbox.filez.com/l/XXXX` 或 `console.box.lenovo.com/l/XXXX` 短链接
- 用户想知道某个 Filez 分享里有哪些文件、最新版本是什么
- 用户想获取文件的直接下载链接（用于 wget/curl 自动化下载）
- 用户想监控 SDK 更新（如 RKNPU2、RKLLM 等）

## 核心脚本

所有 API 交互逻辑封装在 `scripts/filez_api.py`，**仅使用 Python 标准库**，无需安装任何依赖。

调用方式：

```bash
# 查询单个链接的最新文件
python <skill_dir>/scripts/filez_api.py --url <short_url> --password <password>

# JSON 输出（便于程序处理）
python <skill_dir>/scripts/filez_api.py --url <url> --password <pw> --json

# 列出目录所有文件（不只是最新的）
python <skill_dir>/scripts/filez_api.py --url <url> --password <pw> --list-all

# 指定子目录
python <skill_dir>/scripts/filez_api.py --url <url> --password <pw> --path "1.2.3"
```

JSON 输出结构：
```json
{
  "meta_host": "meta.zbox.filez.com",
  "code": "ef37a9687973439f94f5b06837f12527",
  "latest": {
    "path": "/RKNPU2_SDK/2.4.2/2.4.2a6.tgz",
    "filename": "2.4.2a6.tgz",
    "modified": "2026-05-27T17:27:06+0800",
    "size": "168.3 MB",
    "download_url": "https://console.box.lenovo.com/v2/delivery/dl_router/...",
    "neid": 11343451649
  }
}
```

## API 认证流程（已逆向验证）

联想 Filez 的认证分三步，**顺序不可颠倒**：

**步骤 1：解析 meta_host 和 delivery code**
- 对短链接发 HEAD 请求，读取 302 `Location` 头
- 格式固定：`https://{meta_host}/link/view/{delivery_code}`
- 两种域名均适用：`meta.zbox.filez.com` 和 `meta.box.lenovo.com`

**步骤 2：获取 Session Cookie**
- GET `https://{meta_host}/link/view/{code}`
- 从响应头 `Set-Cookie` 中提取 `X-LENOVO-SESS-ID`
- 注意：该 cookie 的 domain 是 `www.filez.com`，urllib 的 cookiejar 不会自动保存，需手动从响应头提取

**步骤 3：密码认证，获取 token**
- POST `https://{meta_host}/v2/delivery/auth_ali/{code}?_={timestamp_ms}`
- Body（form-urlencoded）：`password=<密码>`
- Header 必须带 `Cookie: X-LENOVO-SESS-ID=<sess_id>; language=zh`
- 成功返回 `{"token": "..."}`
- **注意**：端点是 `auth_ali`，不是 `auth`（后者返回 403）

**步骤 4：列目录**
- POST `https://{meta_host}/v2/delivery/metadata/{code}?token=<token>&orderby=mtime&sort=desc&offset=0&limit=100`
- Body（form-urlencoded）：`path=<路径>&confirm=no`
- 根目录：`path=`（空字符串）；子目录：`path=/2.4.2`（带前导斜杠）
- **注意**：子目录路径通过 body 的 `path` 参数传递，不拼接到 URL 中

## 目录遍历策略

不同链接的目录结构差异较大：

| 结构类型 | 示例 | 说明 |
|---------|------|------|
| 版本号目录 | `RKNPU2_SDK/2.4.2/文件` | 最新版本目录下的最新文件 |
| 模型库 | `examples/模型名/文件` | 递归进入修改时间最新的子目录 |
| 混合结构 | `quickstart/` + `1.2.3/` | 按修改时间排序，递归最新目录 |

默认策略：**递归进入修改时间最新的子目录**，最大深度 3 层，返回修改时间最新的文件。

## 在 Agent 中使用

当用户提供 Filez 链接时，调用脚本获取信息，然后根据需求：

- **只查询**：展示最新文件信息（路径、时间、大小）
- **生成下载命令**：用返回的 `download_url` 构造 `wget`/`curl` 命令
- **监控更新**：对比上次记录的 `modified` 时间，判断是否有新版本
- **批量处理**：对多个链接循环调用，汇总结果

生成 wget 下载命令示例：
```bash
wget -O "2.4.2a6.tgz" "<download_url>"
# 或用 curl
curl -L -o "2.4.2a6.tgz" "<download_url>"
```

注意：下载链接包含 token，token 有时效性，建议获取后立即使用。

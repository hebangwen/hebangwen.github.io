---
title: 给 DeepSeek Harness 写一个插件：把 Magpie 的用量摊在侧栏里
date: 2026-11-10 01:05:00
updated: '2026-11-12 18:20:09'
tags:
  - DeepSeek Harness
  - DSH
  - Magpie
  - 插件
  - 成本分析
categories:
  - 综合实践
---

Magpie 把每个请求都记了账。这个 DeepSeek Harness 插件把它摊到侧栏：点开图标，今天花了多少、哪个订阅窗口快满，一眼看完。

![Magpie 用量面板：五块读数、成本柱状图与三栏额度卡](/images/dsh-magpie-usage/panel.webp)

## 功能

- 五个数字块：调用次数、成本（按 1 USD = 6.8 折成人民币）、输入 / 输出 token、缓存读取，副行带错误数与缓存命中率
- 成本柱状图：今天按小时，7 天 / 30 天按天；点一根柱子，下方立刻给出这一桶的金额、调用数与 token 流量，再点收起
- 额度卡片：各 provider 余额、5 小时 / 7 天 / 月度窗口进度条与重置倒计时，读不到会写明原因
- 模型消耗 Top 6 与最近请求流水
- 一键打码：金额、余额与账号尾号换成 `•`，截图不用担心露数字
- 三栏瀑布流：卡片按自身高度排布，下一张填进空当，不留洞
- 停用的供应商会自动腾位：额度卡移出列流，其余卡片回流填满；单张卡也能 `×` 收起，底部可一键恢复
- 随窗口高度收缩：窗口矮时收紧图表、行数与留白，一屏就能看到重点
- 自动刷新可选 5 / 10 / 30 / 60 秒，页面切到后台自动暂停
- 附带 Agent 工具 `magpie_usage`，对话里直接问用量

## 使用

数据来自 Magpie 网关的只读账本，不写任何文件；成本按配置里的汇率换算，额度余额保留各 provider 原币种。

克隆仓库后把插件目录指给 `plugin_manager` 的 `install_bundle`，装完刷新一次页面。

代码：[dsh-magpie-usage](https://github.com/hebangwen/dsh-magpie-usage)（MIT）

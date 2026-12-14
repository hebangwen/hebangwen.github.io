---
title: powershell-autocomplete
date: 2024-03-28 12:15:37
updated: '2024-10-29 22:38:44'
tags:
hidden: true
---

# Powershell 自动补全

TODO:

- [ ] 编写 ADB 自动补全脚本，能够识别 ADB 设备并补全，类似 zsh 的补全体验
- [ ] SSH 和 SCP 自动补全远程路径

从 Powershell Gallery 上使用 `Install-Module` 安装脚本之后，还需要使用 `Import-Module` 导入模块才能使用，如果希望自动加载，可以添加到 `$PROFILE` 中。

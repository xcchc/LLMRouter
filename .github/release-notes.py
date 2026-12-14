#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 GitHub Release 正文：静态说明 + 资产校验表 + 本次改动。

由 .github/workflows/release.yml 在发布任务里调用，也可以在本地预演：

    python .github/release-notes.py --tag v1.0.3 --assets assets --out release-body.md
"""
import argparse
import hashlib
import os
import subprocess
import sys

# 资产在正文里的固定顺序；不在表里的文件排在后面。
ASSET_ORDER = ("LLMRouter.exe", "LLMRouter-macos-arm64.zip", "LLMRouter-macos-x64.zip")

TEMPLATE = """\
路由器更新，Windows 与 macOS 同步发布。

## 下载哪个

| 系统 | 文件 |
| --- | --- |
| Windows | `LLMRouter.exe` |
| macOS Apple Silicon（M1/M2/M3/M4…） | `LLMRouter-macos-arm64.zip` |
| macOS Intel | `LLMRouter-macos-x64.zip` |

macOS 不确定芯片的话，点左上角苹果菜单 →「关于本机」，看「芯片」一栏。

## Windows

免安装版：把 `LLMRouter.exe` 放到一个单独文件夹里双击即可，不需要装 Python。首次启动会在同目录生成 `config.json` 与 `stats.jsonl`，控制台默认监听 http://127.0.0.1:8765/ 。

- 单个 EXE 自带运行时，删掉文件夹即等于卸载。
- EXE 未做代码签名，SmartScreen 可能提示「已保护你的电脑」，点「更多信息 → 仍要运行」。
- 已经在用旧版的，直接把新 EXE 放进原目录覆盖即可，`config.json` 与 `stats.jsonl` 就在旁边，不会丢；控制台「设置 → 更新」也支持就地更新并重启。

## macOS

1. 下载对应架构的 zip，双击解压得到 `LLMRouter.app`。
2. 拖到「应用程序」文件夹。
3. **首次打开请右键点图标 →「打开」**，在弹窗里再点一次「打开」。

如果提示「无法打开，因为 Apple 无法验证」，在终端执行一次：

```bash
xattr -dr com.apple.quarantine /Applications/LLMRouter.app
```

这个包没有做 Apple 开发者签名和公证（需要付费账号），所以每次重新下载都要走一次放行步骤。

macOS 版的数据不在 `.app` 里，而是：

```
~/Library/Application Support/LLMRouter/
├── config.json
├── stats.jsonl
├── stats-archive-YYYY-MM.jsonl
├── router-error.log
└── crash.log
```

想备份或迁移，复制这个目录即可。macOS 版**不支持**在界面里点「更新并重启」自动替换程序，有新版本时重新下载 zip 覆盖 `LLMRouter.app` 即可，上面那个目录不受影响。

## 校验

| 文件 | 大小 | SHA256 |
| --- | --- | --- |
{checksums}

## 本版改动

{changes}
"""


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _collect_assets(assets_dir):
    names = []
    for name in ASSET_ORDER:
        if os.path.isfile(os.path.join(assets_dir, name)):
            names.append(name)
    for name in sorted(os.listdir(assets_dir)):
        path = os.path.join(assets_dir, name)
        if os.path.isfile(path) and name not in names:
            names.append(name)
    rows = []
    for name in names:
        path = os.path.join(assets_dir, name)
        rows.append(f"| {name} | {os.path.getsize(path):,} | `{_sha256(path)}` |")
    return rows


def _git(*args):
    try:
        # 提交信息是 UTF-8 存的，不能跟着系统区域设置（Windows 上是 GBK）解码
        out = subprocess.run(
            ["git", *args], check=True, capture_output=True,
            text=True, encoding="utf-8", errors="replace",
        )
        return out.stdout.strip()
    except Exception:
        return ""


def _previous_tag(tag):
    """上一个版本标签；没有就返回空串。"""
    for ref in (f"{tag}^", tag):
        prev = _git("describe", "--tags", "--abbrev=0", "--match", "v*", ref)
        if prev and prev != tag:
            return prev
    return ""


def _changes(tag):
    prev = _previous_tag(tag)
    rng = f"{prev}..{tag}" if prev else tag
    subjects = _git("log", "--no-merges", "--reverse", "--pretty=format:%s", rng)
    lines = [f"- {line.strip()}" for line in subjects.splitlines() if line.strip()]
    if not lines:
        return "- 本次没有代码改动。"
    if len(lines) > 40:
        lines = lines[:40] + [f"- 其余 {len(lines) - 40} 条改动见提交历史。"]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True, help="发布标签，例如 v1.0.3")
    parser.add_argument("--assets", required=True, help="下载好的构建产物目录")
    parser.add_argument("--out", required=True, help="输出 Markdown 文件")
    args = parser.parse_args()

    checksums = _collect_assets(args.assets)
    if not checksums:
        print(f"资产目录是空的：{args.assets}", file=sys.stderr)
        return 1

    body = TEMPLATE.format(checksums="\n".join(checksums), changes=_changes(args.tag))
    with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(body)
    print(f"写出 {args.out}：{len(checksums)} 个资产，{len(body)} 字符")
    return 0


if __name__ == "__main__":
    sys.exit(main())

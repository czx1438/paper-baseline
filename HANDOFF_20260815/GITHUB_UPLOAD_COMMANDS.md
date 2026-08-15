# GitHub上传命令（服务器执行）

以下命令只提交白名单目录，不使用`git add .`。

## 1. 进入服务器项目根目录

```bash
cd /root/autodl-tmp/LDM-Morph-main/LDM-Morph-main
```

把本次生成的`XCAT_GITHUB_HANDOFF_20260815.zip`上传到该目录后：

```bash
unzip -o XCAT_GITHUB_HANDOFF_20260815.zip -d .
echo "handoff unzip exit code: $?"
```

## 2. 初始化或连接仓库

新仓库：

```bash
git init
git switch -c research/xcat-v2-anchor-20260815
git remote add origin https://github.com/YOUR_NAME/YOUR_REPO.git
```

已有仓库：

```bash
git switch -c research/xcat-v2-anchor-20260815
git remote -v
```

若已有同名本地分支，使用：

```bash
git switch research/xcat-v2-anchor-20260815
```

## 3. 防止提交数据和checkpoint

```bash
cat >> .gitignore <<'EOF'
logs/
xcat_data/
ldm/data/
*.pth
*.ckpt
*.npy
*.npz
__pycache__/
*.pyc
console.log
EOF
```

## 4. 严格按白名单暂存

```bash
git add .gitignore
while IFS= read -r path; do
  [ -n "$path" ] && git add -- "$path"
done < HANDOFF_20260815/GITHUB_UPLOAD_MANIFEST.txt
```

检查是否误含数据、日志或checkpoint：

```bash
git status --short
git diff --cached --name-only | grep -E '(^|/)(logs|xcat_data|ldm/data)/|\.(pth|ckpt|npy|npz)$' || true
```

上一个检查若输出任何文件，先执行：

```bash
git restore --staged -- path/to/unwanted-file
```

## 5. 提交并推送

```bash
git commit -m "handoff: preserve XCAT V2 Anchor experiments and audits"
git push -u origin research/xcat-v2-anchor-20260815
echo "git push exit code: $?"
```

## 6. 新会话读取方式

新会话先clone/切换该分支，然后第一句话明确要求：

```text
先完整阅读 HANDOFF_20260815/NEXT_CHAT_START_HERE.md 及其中列出的全部文档，再读取当前实验目录源码和smoke test。不要修改代码，先复述当前科学问题、坐标约定、checkpoint协议、已经否定的路线以及当前Uniform Residual Path Oracle Audit的hard checks。
```


# Kaggle Competition Skill

<p align="center"><strong>为 Kaggle 表格比赛准备的 Codex Skill 与本地实验工具</strong></p>
<p align="center">
  <a href="https://github.com/chen-zimo/kaggle-competition-skill/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/chen-zimo/kaggle-competition-skill/actions/workflows/ci.yml/badge.svg"></a>
</p>
<p align="center">
  <a href="QUICK_START.md">实战指南</a> ·
  <a href="skills/kaggle-competition/SKILL.md">Skill 入口</a> ·
  <a href="README.en.md">English</a> ·
  <a href="LICENSE">MIT License</a>
</p>

先把线上评估要回答的问题转成可信的本地 validation，再用同一组折比较 baseline 与假设实验。每次运行保留配置、环境、折模型、折外预测（OOF）和选择依据，便于追查分数变化、恢复中断实验，以及复核即将提交的 CSV。

```mermaid
flowchart LR
    A["赛题与数据审计"] --> B["验证设计与确认"]
    B --> C["Baseline 与 OOF"]
    C --> D["假设实验与复盘"]
    D --> E["人工批准后导出"]
```

## 快速体验

需要 Python 3.12–3.14。命令使用 macOS 或 Linux 的 shell，Windows 可在 WSL 中运行。演示从头生成测试数据，运行时无需 Kaggle 账户。

```bash
git clone https://github.com/chen-zimo/kaggle-competition-skill.git
cd kaggle-competition-skill
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tools/synthetic_demo.py --report artifacts/synthetic-report.json
```

终端报告演示通过后，打开 `artifacts/synthetic-report.json`。其中 `baseline` 和 `paired_fold_deltas` 展示各折结果与配对差异，`project_dashboard` 和 `retrospective` 展示工作流生成的记录。演示使用模拟审批，生成的分数仅对应合成数据。

## 在 Codex 中使用

在刚克隆的仓库中打开 Codex，仓库已提供 `.agents/skills/` 入口。要在其他项目使用，把完整的 Skill 目录复制过去，然后在目标项目里新开 Codex 会话。

```bash
# 在目标项目根目录执行，替换克隆目录的路径
mkdir -p .agents/skills
cp -R /path/to/kaggle-competition-skill/skills/kaggle-competition .agents/skills/
```

使用复制后的 Skill 时，在目标项目的 Python 环境安装 `.agents/skills/kaggle-competition/assets/requirements.txt`。Skill 的说明、模板、命令行脚本都在这个目录内。[Codex 的仓库级 Skill 说明](https://developers.openai.com/blog/skills-agents-sdk)

> 使用 $kaggle-competition 启动这个比赛。比赛链接是……，本地数据路径是……。请先核对 evaluation 和 rules，建立项目并审计数据。到 H1 时向我解释一个样本代表什么、这个指标奖励什么，以及当前最需要确认的风险。

也可以直接使用 Python CLI。真实比赛的配置、逐步命令与产物路径见[实战指南](QUICK_START.md)。

## 支持范围

| 环节 | 可用能力 |
| --- | --- |
| 数据与 validation | CSV 审计；随机、二分类分层、按组、按时间验证；相同时间值可整块切分；预处理按训练折拟合 |
| 训练与评估 | 单目标二分类或回归；线性、dummy、随机森林与梯度提升；逐折分数、OOF 错误与子群分析 |
| 复现与恢复 | 记录数据、代码、配置、环境与模型哈希；按折恢复中断训练；重放本项目可信的模型；比较打乱切分的敏感性 |
| 提交准备 | 核对 CSV 的列、行数、字面 ID、顺序和预测域。经明确批准导出对应文件，由参赛者上传 |
| 可选 Kaggle CLI | 查询比赛文件与规则页面、查看已有 Notebook 版本、取得指定产物。凭据由参赛者通过官方工具配置 |

内置 trainer 面向小到中等规模的 CSV 二分类和回归。CV、NLP、多模态和需要预测时点特征的面板预测提供适配指导，需要项目自己的 trainer。[适配边界](skills/kaggle-competition/references/adapters.md) · [Kaggle CLI 参考](skills/kaggle-competition/references/kaggle-cli.md)

## 验证与许可

```bash
python -m unittest discover -s tests -v
```

测试覆盖合成工作流、验证折、审批和产物一致性。测试与演示无需比赛数据，未衡量 Kaggle 榜单表现。

本项目由个人维护，采用 [MIT License](LICENSE)。Kaggle 接口来自其官方 CLI，参赛应遵循对应比赛规则。[第三方说明](THIRD_PARTY_NOTES.md)

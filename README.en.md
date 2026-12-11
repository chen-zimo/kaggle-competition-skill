# Kaggle Competition Skill

**A Codex skill and local Python toolkit for tabular Kaggle competitions.**

[简体中文](README.md) · [Skill entry](skills/kaggle-competition/SKILL.md) · [Real competition walkthrough (Chinese)](QUICK_START.md) · [MIT License](LICENSE)

Design a validation split around what the competition evaluates, then use the same folds to compare a baseline with experiments tied to specific hypotheses. The workflow records the configuration, environment, out-of-fold (OOF) predictions, and decisions for each run.

## Run the demo

Use Python 3.12–3.14 on macOS or Linux, or inside WSL on Windows. The demo generates its own data and runs without a Kaggle account.

```bash
git clone https://github.com/chen-zimo/kaggle-competition-skill.git
cd kaggle-competition-skill
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tools/synthetic_demo.py --report artifacts/synthetic-report.json
python -m unittest discover -s tests -v
```

Open `artifacts/synthetic-report.json` to inspect per-fold scores, paired deltas, the project dashboard, and the retrospective. The demo uses simulated decisions and makes no network submissions.

## Use with Codex or the CLI

Open the cloned repository with Codex, or copy the complete `skills/kaggle-competition` directory to `.agents/skills/` in another workspace and start a Codex session there. When using a copied skill, install its `assets/requirements.txt` in the destination Python environment. [Codex repository-level skill documentation](https://developers.openai.com/blog/skills-agents-sdk)

> Use $kaggle-competition for this competition. The competition URL is … and my local data is in …. Verify the evaluation and rules, set up the project, and audit the input. Stop at H1 and explain the sample unit, what the metric measures, and the biggest unresolved validation risk.

The skill and its generated project notes are primarily documented in Chinese. The command-line interface and help are available in English. Run `python tools/kaggle_workflow.py --help` from the checkout, or run `python .agents/skills/kaggle-competition/scripts/kaggle.py --help` from a workspace with the copied skill.

## What runs locally

- CSV audits, random and stratified splits, group splits, and splits over ordered rows or timestamp blocks.
- Single-target binary classification and regression, with preprocessing fitted inside each training fold and OOF error analysis.
- Hash-checked run artifacts, fold-level recovery, prediction replay for trusted local models, and checks for submission format and order.
- Local CSV export after explicit human approval. The participant submits the approved file to Kaggle.

Vision, NLP, multimodal work, and panel forecasting with horizon-specific features require project-specific modeling code. The optional Kaggle CLI integration can inspect competitions and retrieve a selected artifact from an existing Notebook version. [Adapter guidance](skills/kaggle-competition/references/adapters.md) · [Kaggle CLI reference](skills/kaggle-competition/references/kaggle-cli.md)

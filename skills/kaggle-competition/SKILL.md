---
name: kaggle-competition
description: Guide Kaggle competition work from rule intake and leakage-aware validation to baselines, controlled experiments, OOF error analysis, reproducibility, and local submission preparation. Use for a full competition workflow or a focused audit of one of those stages.
license: MIT
---

# Kaggle Competition

用用户当前的语言沟通，保留 metric、validation、OOF 等通用术语。以当前任务确定工作范围。CSV 二分类与回归有可运行的 trainer，其他任务按 [数据类型适配](references/adapters.md) 选择或实现对应流程。

## 局部模式

单点代码维护、validation 审计、现有收据判断或文档更新，以目标项目的源码、接口和事实记录为验收对象；直接完成相关改动与校验。Skill 内部脚本服务正式 CLI 操作或工具自身维护，不是局部任务必须另行审计的一套实现。参考实现不能替代目标项目的 API/Schema。已有相关事实足以支持结论时收束；确有事实缺口时再围绕缺口读资料。

- validation 依据数据生成过程选择：实体、时间、重复样本和预处理的训练范围都可能造成泄漏；成绩能计算不证明实验有效。
- 原始数据、有效配置、代码/环境与产物哈希确定复用范围。任一必要条件已不成立就足以否决复用；正面认可则必须核验全部约定产物与哈希。状态与旧批准只是记录，改变条件属于新实验。
- 引用具体源码、收据与实际执行证据，区分工程校验和真实比赛结果；只交付任务需要的改动与证据。已有 JSON 是状态事实源，Dashboard 是展示；用户明确限定的局部文档更新按当前范围执行。
- Agent 判断不等于本人理解；缺少本人证据时保持 UNKNOWN。已委托的可逆本地工作继续推进，批准记录须绑定真实授权来源。

## 完整模式

任务要求新比赛 intake、实际初始化/训练/恢复/迁移或批准项目状态、提交准备、跨阶段实验或学习时，进入完整模式。只要求解释现有事实、审计或局部修改的任务继续局部模式；范围按所需产出判断，不因出现工作流术语自动升级。进入完整模式后读 [完整工作流](references/full-workflow.md)，再按相应阶段使用 [状态/关卡细节](references/workflow.md) 和 [数据类型适配](references/adapters.md)。工具入口是本目录的 `scripts/kaggle.py`，需要调用时查询相应 help；资源在原位置可用，按任务需要复制模板。

涉及 Kaggle CLI 认证、竞赛侦察或已启动的 Notebook 版本，按需读 [Kaggle CLI 与远程证据](references/kaggle-cli.md)。H7/H8 保留本人决定；登录、协议接受、对外上传/发布、额外费用仍需对应权限。保留哈希、审批、单写入者与可信模型加载约束；详细规则见完整流程。知识升级采用真实跨比赛证据，工程评测不能代替它。

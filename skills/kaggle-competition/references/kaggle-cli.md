# Kaggle CLI 与远程运行证据

远程功能使用可选的官方 `kaggle` CLI。命令示例采用 2.2.5 的语法。运行前查看 `kaggle --version` 与本机对应子命令的 `--help`。[官方包](https://pypi.org/project/kaggle/2.2.5/)

- 官方 CLI 支持 OAuth、`KAGGLE_API_TOKEN`、access token 文件及旧版凭据文件。通过自己的登录环境配置，不复制凭据到项目。只给 Skill 竞赛 slug 或 notebook 版本号。浏览器登录态与终端 CLI 凭据分别核实。[官方安装与认证](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md#authentication)
- `recon --slug SLUG` 读取一页文件清单和三个指定页面，总墙钟预算 60 秒，每步最多 15 秒。发现下一页、空输出、能力不足、失败或超时，保存 `reconnaissance-attempt.json`，完整的旧 `reconnaissance.json` 仍可查阅。检查收据的 slug、日期、版本、结果和清单范围，再引用当次证据。按实际比赛页核对 evaluation、rules、外部数据、配额和提交方式。[比赛 CLI 命令](https://github.com/Kaggle/kaggle-cli/blob/main/docs/competitions.md) · [Kaggle 比赛说明](https://www.kaggle.com/docs/competitions)
- 开始远程计算之前，核对项目决策、允许运行位置、数据/联网/权重许可、写入权限、预算及预期产物。由已获授权的操作者在 Kaggle 启动，记录 `owner/slug/version`、代码/数据版本、环境、seed 和开始时间。`push` 默认会运行，`--no-run` 仍会保存远程版本。遇到启动超时，先到版本历史核对本次操作是否已落地，避免重复启动。[Notebook CLI 文档](https://github.com/Kaggle/kaggle-cli/blob/main/skills/references/kernels.md)
- `remote --action status --kernel OWNER/SLUG/VERSION` 单次查询既有版本，返回结构化状态。断开后沿用同一版本号；先在官方页面查看运行失败原因或日志，再决定是否需要另一次已批准的运行。`remote` 不打印原始远程失败信息或日志。状态读取限 15 秒，下载限 45 秒，每次调用只尝试一次；权限错误或超时先诊断再手动重试。账号能否读该版本、可用的加速器和额度由账号及比赛当前设置决定。
- `remote --action fetch --kernel OWNER/SLUG/VERSION --id LOCAL-ID --file metrics.json` 在成功状态下下载一个明确的根目录产物。提供小且已知用途的文件名。CLI 可能附带 notebook 日志，工作流只保留请求文件及版本、大小、SHA-256 收据，已有 ID 拒绝覆盖。状态和收据证明取件过程，可进一步用项目指标或 schema 检验内容。
- 正式 submission 仍需 H7 人工明确批准。核对该比赛要求文件提交还是从指定 Notebook 版本提交、当前提交额度及对应文件。Core 提供本地准备和导出，提交由用户操作。[提交命令与方式](https://github.com/Kaggle/kaggle-cli/blob/main/docs/competitions.md)

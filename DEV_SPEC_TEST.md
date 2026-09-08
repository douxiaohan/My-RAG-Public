# DEV_SPEC_test.md

版本：v1.0
日期：2026-09-07

目的
---
为“从用户端对所有功能进行测试”提供一份可执行、优先级化的测试规范与实施计划，包含：用户可见功能映射、P0/P1/P2 测试用例清单、5 条端到端用户旅程、所需夹具（fixtures）、CI 集成建议（使用 local-chroma-sqlite），以及工作量估算与第一周里程碑。

约束与范围
---
- 覆盖入口：CLI（`scripts/`）、HTTP API（`src/legal_rag/api`）、Streamlit 仪表盘（`src/legal_rag/dashboard`）、摄取（ingest）、检索/生成链路（retrieval + generation）、安全层（SecureQueryService）、向量存储生命周期（Chroma/Faiss）、观测（trace/metrics）。
- 浏览器测试：不做（按用户选择），因此 Dashboard 的浏览器交互自动化测试不在 P0 范围内；Server/Module 层断言仍需覆盖。
- CI 向量 DB：采用 local Chroma sqlite（测试时在临时路径创建/销毁），避免外网依赖。

总体测试策略
---
- 单元测试（pytest）：覆盖核心逻辑与小模块。
- 集成测试（pytest，使用 mock 与 local-chroma-sqlite）：验证模块组合与边界情况。
- 端到端（E2E）：覆盖 CLI、API、摄取与检索的关键用户旅程（使用 pytest + httpx / subprocess）。
- 烟雾（Smoke）：将 P0 子集设置为 PR gate，在 CI 中快速运行。
- 性能（可选）：检索延迟基准（pytest-benchmark / locust）列为后续工作（P2）。

要测的用户可见功能（映射）
---
- Query CLI: `scripts/query.py` — 命令行检索、filter、top-k、verbose 输出
- Ingest CLI: `scripts/ingest.py` — 文件发现、摄取管道、manifest 去重、输出报告
- Dashboard Run: `scripts/run_dashboard.py` / `src/legal_rag/dashboard/app.py` — 启动 Streamlit 的命令逻辑与 trace sink
- API Server: `src/legal_rag/api/server.py` — `POST /query`, `GET /health`, `create_app` 工厂
- Secure Service Builder: `src/legal_rag/app.py` — `build_secure_query_service`（权限/脱敏/审计）
- Ingestion pipeline: `src/legal_rag/ingestion/*`
- Retrieval stack: `src/legal_rag/retrieval/*`
- Libraries: `src/legal_rag/libs/*`（embedding/llm/vectorstore）

现有测试清单（高层）
---
- 全局夹具：`tests/conftest.py`（提供 `settings` 与 `sample_settings_data`）
- 大量单元测试位于 `tests/unit/`，已覆盖检索、splitter、ingestion 子模块、向量存储、reranker、安全模块等
- 存在 e2e/acceptance 基础：`tests/e2e/`（请在后续迭代复查具体用例与覆盖情况）

发现的关键覆盖空白
---
- Dashboard UI 浏览器层自动化测试被排除（按选择）。
- CI 中对 local Chroma 的初始化/清理未标准化，需要 fixture 支持（`chromadb_local`）。
- SecureQueryService 的端到端越权/审计行为需新增集成测试。
- scripts/ingest.py 的多格式样例测试、manifest skip 场景需样本文件（`tests/fixtures/files/`）。

P0 测试用例（必须在 PR/主分支 CI 通过）
---
TC-P0-01 | Query API 基本响应 | Integration
- 前置：`settings` fixture，`mock_retriever` 或 local-chroma-sqlite pre-seed
- 步骤：使用 `create_app(settings)` 构建 app；以 httpx（ASGI client）POST `/query` 输入 `{"query":"合同 违约"}`。
- 期望：HTTP 200；返回包含 keys: `query, conclusion, basis, evidence_sources, uncertainty, citations, route, error`。
- 夹具：`settings`, `mock_retriever` / `chromadb_local`
- 工具：pytest + httpx (or starlette TestClient)
- 覆盖：`src/legal_rag/api/server.py`

TC-P0-02 | Query CLI 函数化调用 | CLI/Integration
- 前置：`settings` fixture
- 步骤：以单元方式直接调用 `scripts.query.query(settings, text, ...)` 或运行脚本子进程并捕获 stdout
- 期望：返回非空結果列表；脚本退出码为 0（或函数返回期望結果）
- 夹具：`settings`, `mock_retriever`
- 工具：pytest (prefer direct function call)
- 覆盖：`scripts/query.py`

TC-P0-03 | Ingest 小样本文件 | E2E
- 前置：在 `tests/fixtures/files/` 放置小型示例文件（pdf/docx/html）；临时 manifest 路径
- 步骤：调用 `scripts.ingest.build_pipeline(settings, manifest_path)` 并运行 `pipeline.run([files])`
- 期望：`IngestionReport.ingested > 0`，`errors == []`；若使用 `--skip` 参数，manifest 生效
- 夹具：sample files, temp manifest
- 工具：pytest
- 覆盖：`scripts/ingest.py` 與 `src/legal_rag/ingestion/*`

TC-P0-04 | SecureQueryService 权限与审计 | Integration
- 前置：调用 `build_secure_query_service(settings)`，并把 llm/embedding/reranker/vectorstore 替换为 mocks
- 步骤：以不同用户上下文（有权限/无权限）发起查询，检查返回结果与 audit log
- 期望：越权者得到受限响应或空 evidence；audit logger 写入 trace（sqlite）
- 夹具：mock users, `sqlite` trace sink fixture
- 工具：pytest
- 覆盖：`src/legal_rag/app.py` 与 `src/legal_rag/security/*`

TC-P0-05 | Health endpoint | Smoke
- 前置：`create_app(settings)`
- 步骤：GET `/health`
- 期望：HTTP 200，body `{"status":"ok"}`
- 工具：pytest + httpx

P1 / P2 用例（摘要）
---
- Dashboard navigation smoke（P1，但按用户选择不做浏览器测试，可转为服务端模块加载断言）
- Vectorstore persistence: 写入/读回/filters（P1）
- Generation pipeline edge-case：LLM 异常/超时处理（P1）
- 性能基准：检索延迟（P2）

端到端用户旅程（映射到用例）
---
Flow-1: Dashboard 发起查询（P0）
- 映射：TC-P0-01

Flow-2: 管理员批量摄取新文档（P0）
- 映射：TC-P0-03, TC-P1-02

Flow-3: CLI 快速查询（P0）
- 映射：TC-P0-02

Flow-4: API 服务化问答（P0）
- 映射：TC-P0-01, TC-P0-05

Flow-5: 权限与脱敏场景（P0）
- 映射：TC-P0-04

需新增/改进的测试基础设施（夹具与实现建议）
---
- `tests/fixtures/files/`: 小型示例文档（pdf/docx/html），每个小于 200 KB，便于在 CI 中存储与运行
- `tests/fixtures/` README：说明如何更新/再生成样例文件
- `tests/conftest.py` 增强（下一步实现）:
  - `mock_llm`、`mock_embedding`、`mock_reranker` fixtures（provider=mock 工厂）
  - `chromadb_local` fixture：在临时目录创建 Chroma sqlite DB，yield 后删除；在 CI 中复用
  - `trace_db` fixture：临时 sqlite trace sink
- Mock 策略：优先使用 repo 内已存在的 `mock` provider；当无法满足时，使用 lightweight in-memory mocks
- 环境：新增 `tests/settings/test_settings.yaml`，并在 CI 中通过 `TEST_SETTINGS_PATH` 环境变量注入

CI 集成（GitHub Actions 建议，使用 local-chroma-sqlite）
---
Pipeline outline (jobs):
1. unit-tests (PR gate) — run pytest -k "not integration and not e2e" — 快速反馈 P0 单元
2. integration (PR gate) — 启动 chromadb_local fixture pre-seed（脚本或 pytest fixture）并运行 integration tests
3. e2e-smoke (merge gate or nightly) — run core E2E (TC-P0-02/03/04)
4. artifacts — 收集 junit xml, coverage, test logs

示例 CI steps (descriptive):
- checkout
- setup-python
- pip install -e .[test,api]
- pytest -q --junitxml=results/junit.xml

CI secrets: 使用 mock providers; 不在 CI 中放真实 API key。Chroma sqlite 存放在 runner workspace 的临时路径，测试结束后清理。

工作量估算与第一周里程碑
---
- 小（1-2 工作日）: 写入 `DEV_SPEC_test.md`（已完成）、添加 `tests/fixtures/README.md`、完善 `tests/conftest.py` 的基本样例（mock settings）
- 中（3-7 工作日）: 实现 `chromadb_local` fixture、TC-P0-01..TC-P0-05 的测试用例实现并在本地跑通、CI job 初版
- 大（1-3 周）: 完整覆盖仪表盘（若改回做浏览器测试）、性能测试流水线、长期稳定化

P0（第一周）清单
---
- 完成 `DEV_SPEC_test.md`（现在）
- 新增 fixtures README（现在）
- `tests/conftest.py` 增强：`chromadb_local`, `trace_db`, `mock_*` fixtures（开始实现）
- 实现并验证 TC-P0-01、TC-P0-05（API 基本与健康）並加入 CI

验收准则
---
- PR 合并需 P0 tests 全部通过
- 本地开发者能按 `DEV_SPEC_test.md` 复现並通过 P0 流程
- 文档：`DEV_SPEC_test.md` 与 `tests/fixtures/README.md` 完成

下一步
---
- 按用户授权，我将：
  1. 在 repo 中创建/提交 `tests/conftest.py` 的 fixture 增强（chromadb_local, trace_db, mock providers）並实现 TC-P0-01 和 TC-P0-05 测试；
  2. 在 CI 添加 `unit-tests` job 把 P0 集合作为 PR gate（草案）。

---
(文件结束)
# My-RAG-Public
## legal-rag
Enterprise RAG for legal documents — pluggable components, auditable &amp; traceable, low hallucination, fully local observability

本人AI Coding的第一个项目希望向大家多多学习，点点star
面向**法务文档**的企业级检索式问答引擎（RAG），解决「依据文档的问答」问题。

- 仅基于企业内部知识库回答，**不依赖联网搜索**，数据不出内网
- 私有化部署，强调**可追溯、可审计、低幻觉**
- 六类组件**全可插拔**（LLM / Embedding / Reranker / VectorStore / Splitter / Evaluator），替换后端不改业务代码
- 可观测性**全本地**（Streamlit Dashboard + SQLite trace + JSONL 日志，不依赖 LangSmith 等外部平台）
- 评估体系以 **RAGAS** 为主线，叠加法务扩展指标（引用率 / 条款命中率 / 幻觉率）

---

## 架构分层

三条主链路 + 一套治理贯穿始终：

```
摄取链路   Loader → 清洗 → 分块 → 元数据增强 → Dense+Sparse 编码 → 向量库/BM25 入库
检索链路   QueryProcessor → Dense+BM25 双路召回 → RRF 融合 → 权限/版本过滤 → Rerank
生成链路   证据对齐 → 四段式生成（结论/依据/证据来源/不确定性说明）+ 引用来源
治理      权限过滤 / 脱敏 / 审计（贯穿在线链路） · Trace / 日志 / 指标（贯穿全链路）
```

---

## 特性一览

| 能力 | 说明 |
|------|------|
| 摄取 | PDF（MinerU，无 OCR）/ Word / Excel / PPT / HTML → 结构分块 → 元数据增强 → Dense+Sparse 编码 → 幂等入库 |
| 检索 | QueryProcessor（中文分词 + filter 语法）→ Dense + BM25 双路召回 → RRF 融合 → 权限/版本过滤 → Rerank |
| 生成 | 证据对齐 + 四段式输出（**结论 / 依据 / 证据来源 / 不确定性说明**）+ 引用来源 |
| 路由 | 规则优先（关键词/文件类型 → 目标库），小模型分类兜底 |
| 安全 | 权限三层纵深防御（检索前/召回后/生成前）、输出层脱敏、append-only 哈希链审计 |
| 可观测 | TraceContext 打点（Ingestion/Query 双链路）、JSONL 日志、SQLite trace、六页面本地 Dashboard |
| 评估 | Golden 测试集 + RAGAS 四指标 + 法务三指标 + 回归基线比对 + DeepSeek LLM Judge |

---

## 快速开始

```bash
# 1. 创建虚拟环境并安装（含测试依赖）
uv venv
uv pip install -e ".[dev]"
# 或使用 pip：pip install -e ".[dev]"

# 2. 复制环境变量模板并按需填写（敏感凭据只存 .env，不入库）
cp .env.example .env

# 3. 验证配置加载
python -m legal_rag

# 4. 运行测试
pytest
```

> Python ≥ 3.10；核心骨架仅依赖 `PyYAML` + `python-dotenv`，其余按用途作为可选依赖分组（见 [部署文档](docs/deployment.md)）。

---

## 端到端使用

```bash
# ① 摄取：把文档写入向量库（按 config/settings.yaml 的 provider 组装管道）
python scripts/ingest.py data/raw -r --skip
python scripts/ingest.py a.pdf b.docx --config config/settings.yaml

# ② 检索：只召回，不生成
python scripts/query.py "劳动合同法 试用期解除" --filter "department=法务部" -v

# ③ 问答 API（四段式返回）
uvicorn legal_rag.api.server:create_app --factory   # 或 python -m legal_rag.api.server
#    POST /query  {"query": "...", "filter": null, "top_k": null}
#    GET  /health

# ④ 本地 Dashboard（六页面，端口 8501）
python scripts/run_dashboard.py --port 8501

# ⑤ 离线评估 + 回归比对
python scripts/eval.py --save-baseline            # 生成报告并保存基线
python scripts/eval.py --check-baseline           # 与基线比对，有回归退出码 1

# ⑥ 全链路验收（可运行/可配置/可替换/可观测/可审计，离线一键跑）
python scripts/acceptance.py
```

Dashboard 六页面：

| 页面 | slug | 说明 |
|------|------|------|
| 系统总览 | `overview` | KPI 指标 |
| 数据浏览 | `data` | 文档 / 分块 / 元数据 + 权限 / 版本筛选 |
| Query 追踪 | `query_trace` | 单条问答完整链路 |
| Ingestion 追踪 | `ingestion_trace` | 摄取进度与结果 |
| 评估面板 | `eval` | 离线评估结果 |
| 智能问答 | `qa` | 交互式问答 |

完整 CLI 参数与示例见各脚本 docstring 及 [部署文档](docs/deployment.md)。

---

## 配置驱动

所有后端选型、超参、路径均从 [config/settings.yaml](config/settings.yaml) 读取，**禁止硬编码**。敏感凭据不写进 settings.yaml，而是通过 `api_key_env` 引用环境变量名，实际值只放 `.env`（已 gitignore）。

| 组件 | provider 可选值 | 依赖（可选分组） |
|------|----------------|-----------------|
| LLM | `openai_compatible` · `azure` · `ollama` · `mock` | `[llm]`（openai / ollama） |
| Embedding | `local_bge` · `openai` · `azure` · `ollama` · `mock` | `[embedding]`（sentence-transformers 等） |
| Reranker | `cross_encoder` · `llm` · `none` | `[reranker]`；`none` 零依赖回退 |
| VectorStore | `chromadb` · `faiss` · `memory` | `[vectorstore]`；`memory` 零依赖（离线/单测） |
| Splitter | `structure` · `recursive` · `table` · `fixed` · `mock` | 自研，无重依赖 |
| Evaluator | `ragas` · `legal` · `mock` | `[eval]`（ragas）；`legal` 自研 |

所有后端实现**惰性导入**第三方依赖：配置选了某个 provider 但缺依赖时，调用点抛出 `ConfigError`（来自 `legal_rag.core.errors`）并给出安装提示，不会在 import 阶段崩。

> 评测的 LLM Judge 走 OpenAI 兼容协议（默认 DeepSeek），由 `evaluator.judge_*` 配置段控制，密钥同样只放 `.env`。

---

## 目录结构

```
my-rag/
├── DEV_SPEC.md            # 开发规范（单一事实来源，7 章）
├── DEV_SPEC_TEST.md       # 测试基座规范（夹具 + P0 用例 + CI）
├── config/settings.yaml   # 配置驱动（provider + 超参 + 路径）
├── src/legal_rag/
│   ├── core/              # 配置加载 / 数据契约 / 异常 / 注册表
│   ├── libs/              # 可插拔层（抽象基类 + 工厂 + 后端实现）
│   ├── ingestion/         # 摄取管道（load/clean/split/enrich/encode/upsert）
│   ├── retrieval/         # 检索（query_processor/dense/sparse/rrf/hybrid/rerank）
│   ├── generation/        # 四段式模板 / 证据对齐 / 生成
│   ├── router/            # 规则路由 + 分类兜底
│   ├── security/          # 权限过滤 / 脱敏 / 审计 / User 上下文
│   ├── observability/     # TraceContext / JSONL 日志 / SQLite store
│   ├── api/               # FastAPI 问答接口
│   └── dashboard/         # Streamlit 六页面本地管理平台
├── scripts/               # ingest / query / eval / run_dashboard / acceptance CLI
├── tests/                 # unit / integration / e2e / fixtures(golden)
├── docs/                  # 部署与运行文档
├── data/                  # raw / parsed / vectorstore
├── logs/                  # JSONL 日志
└── runs/                  # trace.db + 评估结果
```

---

## 安全要点

- **权限**：`PermissionFilter` 三层纵深防御——检索前 pre-filter、召回后 post-filter、生成前 pre-generation；多轮追问每轮重新过滤，检索上下文不跨用户缓存。
- **脱敏**：发生在**输出层**（入库保留原文，保证依据可追溯）；`Redactor` 正则 + 关键词识别，脱敏记录同步写审计。
- **审计**：`AuditLogger` append-only + `prev_hash` 哈希链，篡改可检测；与 trace 共享 `trace_id` 打通「技术诊断 ↔ 合规证据」。

---

## 文档

- 总体方案与业务边界：[plan.md](./plan.md)
- 开发规范（单一事实来源）：[DEV_SPEC.md](./DEV_SPEC.md)
- 测试基座规范：[DEV_SPEC_TEST.md](./DEV_SPEC_TEST.md)
- 部署与运行（开箱即用 + 可复现）：[docs/deployment.md](docs/deployment.md)

# 部署与运行（开箱即用 + 可复现）

本文档回答两个问题：**最小依赖下怎么把系统跑起来**（开箱即用），以及**换了机器怎么一键复现同一套环境**（可复现）。

---

## 1. 环境要求

| 项 | 要求 | 说明 |
|----|------|------|
| Python | ≥ 3.10（推荐 3.11） | ML 生态兼容性最佳 |
| 包管理 | `uv`（首选）或 `pip` | 依赖锁版本、可复现 |
| 平台 | Linux / Windows / macOS | 内网私有化部署 |
| GPU | 可选 | 本地 BGE embedding / rerank 用 GPU 加速；无 GPU 时 `device: cpu` 回退 |

核心骨架仅依赖 `PyYAML` + `python-dotenv`；其余能力按需安装（见 §3 依赖分组）。

---

## 2. 开箱即用（最小可用链路）

### 2.1 安装与配置

```bash
# 创建环境（uv 或 pip 二选一）
uv venv && uv pip install -e ".[dev]"      # 含测试依赖
# pip install -e ".[dev]"

# 敏感凭据只放 .env（已 gitignore，绝不提交）
cp .env.example .env
# 编辑 .env 填入 DEEPSEEK_API_KEY / OPENAI_API_KEY / AZURE_* 等
```

验证配置加载：

```bash
python -m legal_rag
# 输出 app.name / llm.provider / embedding.provider ... 即配置可读
```

### 2.2 选择运行档位

`config/settings.yaml` 决定整套后端选型。按网络与硬件条件，三档典型组合：

| 档位 | llm | embedding | reranker | vectorstore | 依赖 |
|------|-----|-----------|----------|-------------|------|
| **纯离线** | `ollama` | `local_bge` | `cross_encoder` / `none` | `chromadb` / `faiss` | `[llm] [embedding] [reranker] [vectorstore]`（本地模型） |
| **在线 LLM + 本地检索** | `openai_compatible`（DeepSeek） | `local_bge` | `cross_encoder` | `chromadb` | `[llm] [embedding] [reranker] [vectorstore]` |
| **最小验证（无模型）** | `mock` | `mock` | `none` | `memory` | 无（骨架依赖即可） |

> 最小验证档不产出可用答案，仅用于验证管道/测试/离线冒烟跑通。

### 2.3 摄取 → 检索 → 问答 → 观测

```bash
# 摄取（按 settings.yaml 组装管道，重复摄取幂等）
python scripts/ingest.py data/raw -r --skip

# 纯检索
python scripts/query.py "试用期解除" --filter "department=法务部" -v

# 问答 API（FastAPI 四段式）
python -m legal_rag.api.server            # 或 uvicorn legal_rag.api.server:create_app --factory

# 本地 Dashboard（五页面）
python scripts/run_dashboard.py --port 8501
```

---

## 3. 依赖分组（可复现）

`pyproject.toml` 把依赖按用途拆成 optional groups，**按需安装**，避免为不需要的能力引入重依赖：

| group | 依赖 | 启用能力 |
|-------|------|---------|
| `loader` | python-docx / openpyxl / python-pptx | Word/Excel/PPT 解析 |
| `llm` | openai / ollama | OpenAI 兼容 / Azure / Ollama LLM |
| `embedding` | sentence-transformers / openai / ollama | 本地 BGE / OpenAI / Ollama 向量化 |
| `reranker` | sentence-transformers | Cross-Encoder 精排 |
| `vectorstore` | chromadb / faiss-cpu | ChromaDB / FAISS 向量库 |
| `sparse` | rank-bm25 / jieba | 中文分词 + BM25 稀疏检索 |
| `eval` | ragas | RAGAS 四指标评估 |
| `api` | fastapi / uvicorn | 问答 Web API |
| `dashboard` | streamlit | 本地管理平台 |
| `dev` | pytest / pytest-mock / pytest-asyncio | 测试基座 |

一次性装齐常用能力：

```bash
uv pip install -e ".[loader,llm,embedding,reranker,vectorstore,sparse,api,dashboard]"
```

### 特殊依赖：MinerU（PDF，无 OCR）

PDF 走 MinerU 命令行解析（`method: mineru`），非 pip 包、需单独安装：

```bash
pip install 'mineru[core]'
```

调用 `scripts/ingest.py` 处理 PDF 时，若 `mineru` 不在 PATH，抛出 `ConfigError` 并给出该提示。仅处理 Word/Excel/PPT/HTML 则不需要 MinerU。

---

## 4. 配置与密钥管理

- **配置来源**：默认 `config/settings.yaml`；可用环境变量 `LEGAL_RAG_CONFIG` 覆盖路径。
- **敏感凭据只存 `.env`**（gitignore），settings.yaml 不写明文，只写 `api_key_env: DEEPSEEK_API_KEY` 引用环境变量名。
- **内网约束**：本系统不发起联网搜索；选型 `ollama` + `local_bge` + `chromadb` 可做到完全离线。若用 DeepSeek/Azure 等在线 LLM，仅模型推理调用其接口，检索库与文档数据仍在本机。

`.env` 示例（见 [.env.example](../.env.example)）：

```bash
DEEPSEEK_API_KEY=sk-...
OPENAI_API_KEY=sk-...
AZURE_OPENAI_API_KEY=...
AZURE_OPENAI_ENDPOINT=https://<your>.openai.azure.com/
```

---

## 5. 组件 provider 替换（可插拔）

改 `config/settings.yaml` 对应段落的 `provider` 即可切换后端，**不改业务代码**：

```yaml
llm:
  provider: openai_compatible   # openai_compatible | azure | ollama | mock
embedding:
  provider: local_bge           # local_bge | openai | azure | ollama | mock
reranker:
  provider: cross_encoder       # cross_encoder | llm | none
vectorstore:
  provider: chromadb            # chromadb | faiss | memory
splitter:
  provider: structure           # structure | recursive | table | fixed | mock
evaluator:
  providers: [ragas, legal]     # ragas | legal | mock
```

新增后端：实现对应抽象基类并加一行 `@XFactory.register("name")` 即可注册，工厂无需改动。

---

## 6. 可观测与产物目录

| 目录/文件 | 内容 |
|-----------|------|
| `logs/` | JSONL 结构化日志（每行一个 JSON 事件，含 `trace_id`） |
| `runs/trace.db` | SQLite trace（span 落表，供 Dashboard 聚合查询） |
| `runs/eval/` | 评估结果（`summary.json` + `report.md` + `baseline.json`） |
| `data/vectorstore/` | 向量库持久化（chromadb/faiss 落盘） |

上述 `logs/`、`runs/`、`data/vectorstore/` 均为运行产物，已 gitignore。

---

## 7. 故障排查

| 现象 | 原因 | 处理 |
|------|------|------|
| `ConfigError: 缺少 xxx` | 配置的 provider 对应依赖未安装 | `pip install -e '.[<group>]'`，错误信息自带提示 |
| `ConfigError: 未知的 <component> provider` | settings.yaml 写了未注册的 provider | 检查拼写；可选值见 §5 |
| `PDF Loader 需要 MinerU` | 处理 PDF 但 `mineru` CLI 不在 PATH | `pip install 'mineru[core]'` |
| Dashboard 无数据 | 尚未摄取文档 / 未发起过问答 | 先跑 ingest.py 生成数据、query.py 产生 trace |
| 评估报缺依赖 | ragas 未安装 | `pip install -e '.[eval]'`，`legal` 指标不受影响 |

---

## 8. 验收清单（可运行、可配置、可替换、可观测、可审计）

一键离线验收（五个轴全过则退出码 0）：

```bash
python scripts/acceptance.py
```

- **可运行**：`python -m legal_rag` 校验配置 → `scripts/ingest.py` → `scripts/query.py` → API `/query` → Dashboard 五页面。
- **可配置**：全部后端/超参/路径来自 `config/settings.yaml`，环境变量覆盖 `LEGAL_RAG_CONFIG`。
- **可替换**：六类组件 provider 一键切换，缺依赖清晰报错。
- **可观测**：Query/Ingestion 双链路 TraceContext 打点 + JSONL + SQLite + Dashboard。
- **可审计**：每次问答的查询/访问/拦截/脱敏审计记录 append-only，哈希链防篡改。

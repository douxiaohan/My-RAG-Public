# DEV_SPEC — 法务文档 RAG 开发规范

> 本文件是项目**唯一事实来源（Single Source of Truth）**，供 `auto-coder` 自动开发代理驱动编码。
> 与 [plan.md](./plan.md) 的关系：`plan.md` 定义「为什么做、业务边界、方案选型」；本文件定义「怎么做、架构分层、接口契约、任务排期、测试与验收标准」。
> 章节格式约束：每个一级章节必须形如 `## N. 标题`（`sync_spec.py` 据此切分为 7 个 reference 文件）。

---

## 1. 项目概述

### 1.1 定位

面向**法务文档**的企业级检索式问答引擎（RAG），解决「依据文档的问答」问题：

- 仅基于企业内部知识库回答，**不依赖联网搜索**
- 私有化部署，数据不出内网
- 面向法务条款、制度、合同、合规要求等场景
- 强调**可追溯、可审计、低幻觉**
- 评估体系以 **RAGAS** 为主线，结合法务场景扩展指标

本项目**不是**通用聊天机器人，而是「法务知识问答引擎」。核心价值：

1. 提高法务信息检索效率
2. 让业务人员快速获取依据
3. 支持合规问答与合同风险检索
4. 保证答案有明确来源、可追踪、可复核

### 1.2 目标用户

法务专员、合同经理、风控/合规人员、业务负责人、法务主管。

### 1.3 核心设计原则（本 DEV_SPEC 强制约束）

| 原则 | 说明 |
|------|------|
| **全组件可插拔** | LLM / Embedding / Reranker / VectorStore / Splitter / Evaluator 六类组件一律「抽象基类 + 工厂 + 配置驱动」，替换后端不改业务代码 |
| **可观测性本地化** | 打点、日志、追踪、Dashboard **全部本地**，不依赖 LangSmith / LangFuse / Phoenix 等外部平台 |
| **配置驱动** | 所有后端选型、超参、路径从 `config/settings.yaml` 读取，**禁止硬编码** |
| **TDD** | 每个模块先写测试再实现，外部依赖（LLM/Embedding/向量库）在单测中一律 Mock/Fake |
| **证据优先** | 检索与证据约束是底层核心，文档结构与版本信息优先于模型能力 |
| **可审计** | 每次问答产出可追踪链路（问题 → 召回 → rerank → 生成 → 引用来源 → 权限过滤 → 版本） |

### 1.4 非目标（明确不做）

- 不做联网搜索增强（数据不出内网）
- 不做通用聊天 / 闲聊
- 不做从零训练大模型 / 大规模从零训练 embedding
- 不直接替代法务判断，不输出未经依据的法律推断
- OCR 方案：**PDF 解析不使用 OCR**（法务条款/章节号/表格对 OCR 稳定性要求高，改用 MinerU）

---

## 2. 功能特性

### 2.1 功能全景

```mermaid
flowchart LR
    subgraph 离线 [Ingestion 离线链路]
        DOC[法务文档] --> LOAD[解析 Loader] --> CLEAN[清洗] --> SPLIT[分块 Splitter]
        SPLIT --> META[元数据增强] --> EMB[Dense+Sparse 编码] --> STORE[(VectorStore + BM25 索引)]
    end
    subgraph 在线 [Query 在线链路]
        Q[用户问题] --> QP[QueryProcessor] --> RECALL[Dense+Sparse 召回] --> RRF[RRF 融合]
        RRF --> RR[权限/版本过滤] --> RANK[Rerank 精排] --> GEN[证据对齐+生成]
        GEN --> ANS[四段式回答]
    end
    subgraph 治理 [治理与观测]
        SEC[权限/脱敏/审计] -.贯穿.-> 在线
        TRACE[Trace + 日志 + 指标] -.贯穿.-> 在线
        TRACE -.贯穿.-> 离线
        DASH[Streamlit 本地 Dashboard] --> TRACE
    end
```

### 2.2 六大可插拔组件（核心需求）

> **目标**：下面六类组件是可替换的最小单元。切换后端 = 改 `settings.yaml` 一行 + 安装对应依赖，业务代码零改动。

| 组件 | 抽象基类 | 工厂 | 默认实现 | 备选实现 |
|------|---------|------|---------|---------|
| **LLM** | `BaseLLM` | `LLMFactory` | OpenAI 兼容（DeepSeek/Qwen/vLLM） | Azure OpenAI、Ollama、Mock |
| **Embedding** | `BaseEmbedding` | `EmbeddingFactory` | 本地 BGE（sentence-transformers） | OpenAI、Ollama、Azure |
| **Reranker** | `BaseReranker` | `RerankerFactory` | Cross-Encoder（bge-reranker） | LLM Reranker、`NoneReranker`（回退） |
| **VectorStore** | `BaseVectorStore` | `VectorStoreFactory` | ChromaDB | FAISS、Milvus、Qdrant |
| **Splitter** | `BaseSplitter` | `SplitterFactory` | StructureSplitter（章/节/条/款） | Recursive、Semantic、Table、Fixed |
| **Evaluator** | `BaseEvaluator` | `EvaluatorFactory` | RagasEvaluator | LegalEvaluator（法务扩展）、Custom |

**插件契约（每个组件必须满足）**：
1. 继承对应 `Base*` 抽象基类，实现全部抽象方法。
2. 在 `Factory` 中注册 `provider` 名（字符串）→ 实现类的映射。
3. 构造参数统一从 `settings.yaml` 对应子节注入，不读环境变量外的硬编码。
4. 新增后端 = 新增一个实现文件 + 在工厂注册一行，**不改动 Core/Ingestion/Retrieval 层**。
5. 所有实现类必须可被 Mock（依赖通过构造函数注入，便于单测替换为 Fake）。

### 2.3 可观测性（本地，无外部平台）

> **明确约束**：不使用 LangSmith / LangFuse / Phoenix / W&B 等任何外部观测平台。

- **打点（Tracing）**：`TraceContext` 上下文管理器，记录 span（trace_id / type / 起止时间 / 输入输出 / metadata / 耗时 / 状态），在 Ingestion 与 Query 双链路全阶段打点。
- **日志（Logging）**：结构化 JSON Lines 日志（每行一个事件，含 trace_id 关联），落盘 `logs/`。
- **持久化（Storage）**：trace 元数据写入本地 SQLite（`runs/trace.db`），供 Dashboard 查询。
- **可视化（Dashboard）**：**Streamlit 本地 dashboard**，页面见下表（`src/legal_rag/dashboard/`）。

| 页面 | 文件名 | 内容 |
|------|--------|------|
| 系统总览 | `01_overview.py` | 问答数、平均耗时、召回命中率、幻觉率、权限拦截率等 KPI |
| 数据浏览 | `02_data.py` | 文档/分块/元数据浏览，按权限与版本筛选 |
| Query 追踪 | `03_query_trace.py` | 单条问答的完整链路（问题→召回→rerank→生成→引用） |
| Ingestion 追踪 | `04_ingestion_trace.py` | 文档摄取进度、各阶段耗时、失败重试 |
| 评估面板 | `05_eval.py` | 展示 RAGAS + 法务扩展指标与回归对比 |

- **指标（Metrics）**：检索命中率、关键条款命中率、回答引用率、幻觉率、平均响应时间、失败率、权限拦截率。

### 2.4 权限、安全与治理

- 文档级 / 用户级权限过滤（metadata filter）
- 敏感信息识别与数据脱敏
- 审计日志（访问 / 查询 / 回答记录，保留 trace_id 与时间戳）
- 防越权追问（多轮对话中持续校验权限，不暴露无权限来源内容）
- 版本管理（生效日期 / 修订 / 废止状态，检索时过滤失效版本）

### 2.5 非功能需求

- 私有化部署、内网环境
- 数据安全与权限控制
- 审计日志、来源可追溯
- 可扩展、可迭代、可容器化 / K8s 部署

---

## 3. 技术栈与依赖

### 3.1 运行时与包管理

| 项 | 选型 | 说明 |
|----|------|------|
| 语言 | Python 3.11 | ML 生态兼容性最佳 |
| 包管理 | `uv`（首选）或 `pip` + `pyproject.toml` | 锁依赖、可复现 |
| 配置 | PyYAML | `config/settings.yaml` |
| 环境变量 | `python-dotenv`（`.env`，如 API Key） | 敏感信息不入库 |

### 3.2 核心依赖（按用途）

| 用途 | 依赖 | 说明 |
|------|------|------|
| 编排/工具 | 自研薄抽象层（本仓库 `libs/`） | 不强依赖 LangChain/LlamaIndex；必要时作为可选 adapter |
| HTTP 接口 | FastAPI + uvicorn | 问答 Web API |
| 本地 Dashboard | Streamlit | 可观测性可视化 |
| PDF 解析 | MinerU | 结构化解析（标题/章节/条款/表格/页码），**无 OCR** |
| 中文分词 | jieba | BM25 中文分词、关键词提取 |
| 向量检索库 | chromadb（默认）/ faiss-cpu / pymilvus | 见 3.3 |
| 稀疏检索 | rank-bm25 或自研 BM25Indexer | 倒排索引 + IDF |
| 本地 Embedding/Rerank | sentence-transformers | BGE 系列本地推理 |
| LLM 客户端 | openai SDK（OpenAI 兼容协议） | DeepSeek/Qwen/vLLM/Azure/Ollama 统一走兼容接口 |
| 评估 | ragas + 自研法务指标 | RAGAS 主线 + 扩展 |
| 测试 | pytest / pytest-mock / pytest-asyncio | TDD 基座 |
| 日志 | 标准库 logging + 自定义 JSONL Formatter | 结构化 |

### 3.3 六大组件后端选型明细

| 组件 | 后端 | 依赖 | 选型理由 |
|------|------|------|---------|
| LLM | `openai_compatible`（DeepSeek/Qwen/vLLM） | openai | 协议统一、可私有化 |
| LLM | `azure` | openai | 企业 Azure 场景 |
| LLM | `ollama` | ollama | 纯本地离线 |
| Embedding | `local_bge`（BAAI/bge-m3 或 bge-large-zh-v1.5） | sentence-transformers | 中文法务语义，本地推理，可微调 |
| Embedding | `openai` / `azure` / `ollama` | 同上对应 | 备选 |
| Reranker | `cross_encoder`（BAAI/bge-reranker-v2-m3） | sentence-transformers | 精排质量 |
| Reranker | `llm` | —（复用 LLM） | 无本地重排模型时 |
| Reranker | `none` | — | 回退，保持链路可用 |
| VectorStore | `chromadb`（默认） | chromadb | 轻量、本地、自带持久化 |
| VectorStore | `faiss` | faiss-cpu | 高速内存检索 |
| VectorStore | `milvus` | pymilvus | 企业级大规模 |
| Splitter | `structure` | 自研 | 法务首选：按章/节/条/款分块 |
| Splitter | `recursive` / `table` / `fixed` | 自研 | 兜底 / 表格 / 固定长度 |
| Evaluator | `ragas` | ragas | Faithfulness/Relevancy/Recall/Precision |
| Evaluator | `legal` | 自研 | 引用率/条款命中率/幻觉率（法务扩展） |

### 3.4 环境约束

- 内网部署，无外网依赖（离线模型优先本地 BGE / Ollama）。
- GPU（如 RTX 5070 Ti 16GB）可用于本地 embedding / rerank / 小模型路由加速；无 GPU 时回退 CPU。
- 敏感凭据仅存 `.env`（gitignore），`settings.yaml` 用 `api_key_env` 引用环境变量名。

---

## 4. 测试方案

### 4.1 设计理念：TDD

- **测试即文档**：测试用例是行为规范。
- **外部依赖可 Mock**：LLM / Embedding / Reranker / VectorStore 的真实调用在单元测试中一律 Fake/Mock，集成测试再开真实后端（可选）。
- **分层金字塔**：大量单测 → 中量集成 → 少量 E2E。

```
        /\
       /E2E\         <- 少量，验证关键业务流程
      /------\
     /Integration\   <- 中量，验证模块协作
    /------------\
   /  Unit Tests  \  <- 大量，验证单个函数/类
  /________________\
```

### 4.2 测试分层

#### 4.2.1 单元测试（`tests/unit/`）

| 模块 | 测试重点 |
|------|---------|
| Loader | 格式解析、元数据提取、表格/章节保留 |
| Splitter | 章/节/条/款切分边界、超长回退、元数据透传 |
| Embedding | 维度一致性、批处理、缓存命中 |
| BM25 | 中文分词、停用词过滤、IDF 计算 |
| Retrieval | 纯 Dense/Sparse/Hybrid、RRF 分数、Top-K 排序 |
| Reranker | 分数重排、超时回退、空候选处理 |
| Factory | provider 解析、未知 provider 报错、默认回退 |
| 权限 | 过滤逻辑、越权拦截、脱敏 |
| Evaluator | 指标计算、mock LLM judge |

技术选型：`pytest` + `pytest-mock` + `pytest-asyncio`。

#### 4.2.2 集成测试（`tests/integration/`）

| 场景 | 验证要点 |
|------|---------|
| Ingestion Pipeline | Loader→Splitter→Encode→Upsert 完整流程；幂等（重复摄取不重复） |
| Hybrid Search | Dense+Sparse 融合后 Top-1 命中；某一路无结果时降级 |
| Rerank Pipeline | 权限/版本过滤后候选正确；Reranker 失败回退 |
| Trace | Query/Ingestion 链路 span 完整性、trace_id 关联 |
| FastAPI | 接口返回四段式结构、错误处理、审计落库 |

数据隔离：每个测试使用独立临时库/向量库。

#### 4.2.3 端到端测试（`tests/e2e/`）

- 场景 1：数据摄取（样例 PDF → 向量库 + BM25 索引 → 幂等性）
- 场景 2：问答（query → 回答含结论/依据/来源/不确定性说明）
- 场景 3：Dashboard 冒烟（Streamlit 各页面可加载、trace 可查询）
- 场景 4：权限（无权限用户查询不返回无权限内容）

### 4.3 评估测试（Golden Set 回归）

- 建立 `tests/fixtures/golden/` 法务问答标注集（合同/制度/风控/案例/反例）。
- 每次改动跑 `EvalRunner`，比对 RAGAS 四指标 + 法务扩展三指标，防回归。

---

## 5. 架构设计

### 5.1 分层架构

```mermaid
flowchart TB
    subgraph 接入层
        API[FastAPI 问答接口]
        DASH[Streamlit Dashboard]
        CLI[CLI: ingest/query/eval]
    end
    subgraph 编排层 [Core / 编排]
        ING[Ingestion Pipeline]
        RET[Retrieval]
        GEN[Generation + Router]
        SEC[Security]
        OBS[Observability]
    end
    subgraph 可插拔层 [Libs 可插拔层]
        LLM[LLM]
        EMB[Embedding]
        RER[Reranker]
        VS[VectorStore]
        SPL[Splitter]
        EVAL[Evaluator]
    end
    subgraph 数据层
        RAW[原始文档]
        PARSED[MinerU 解析]
        VSDB[(VectorStore)]
        BM25[(BM25 索引)]
        TRACEDB[(SQLite trace.db)]
        LOGS[JSONL logs]
    end

    API --> ING & RET & GEN
    DASH --> OBS --> TRACEDB & LOGS
    CLI --> ING & RET & EVAL
    ING --> SPL & EMB & VS
    RET --> EMB & RER & VS & BM25
    GEN --> LLM
    SEC --> RET & GEN
    EVAL --> LLM
```

**关键约束**：编排层（Core/Ingestion/Retrieval/Generation）只依赖可插拔层的**抽象基类**，不 import 具体实现；具体实现由 Factory 在运行时按 `settings.yaml` 注入。

### 5.2 目录树（交付清单）

```text
my-rag/
├── DEV_SPEC.md
├── README.md
├── pyproject.toml
├── .env.example
├── .gitignore
├── config/
│   └── settings.yaml
├── src/
│   └── legal_rag/
│       ├── __init__.py
│       ├── core/
│       │   ├── settings.py          # 配置加载与校验
│       │   ├── types.py             # Document/Chunk/ChunkRecord/RetrievalResult 契约
│       │   ├── errors.py            # 统一异常
│       │   └── registry.py          # 组件注册表
│       ├── libs/                    # 可插拔层（抽象基类 + 工厂 + 实现）
│       │   ├── llm/{base,factory,openai_compat,azure,ollama,mock}.py
│       │   ├── embedding/{base,factory,local_bge,openai,ollama}.py
│       │   ├── reranker/{base,factory,cross_encoder,llm_reranker,none}.py
│       │   ├── vectorstore/{base,factory,chroma,faiss,milvus}.py
│       │   ├── splitter/{base,factory,structure,recursive,table,fixed}.py
│       │   └── evaluator/{base,factory,ragas_evaluator,legal_evaluator,custom_evaluator}.py
│       ├── ingestion/
│       │   ├── loader.py            # BaseLoader + Pdf/Word/Excel/Ppt/Html
│       │   ├── cleaner.py
│       │   ├── chunker.py           # Splitter 集成（结构优先+回退）
│       │   ├── metadata.py          # 元数据增强
│       │   ├── encoder.py           # Dense/Sparse 编码
│       │   ├── bm25_indexer.py
│       │   ├── upsert.py            # 幂等写入
│       │   └── pipeline.py          # 编排
│       ├── retrieval/
│       │   ├── query_processor.py   # 中文分词 + filter 语法
│       │   ├── dense.py
│       │   ├── sparse.py
│       │   ├── rrf.py
│       │   ├── hybrid.py            # 并行检索 + 降级
│       │   └── rerank.py            # 权限/版本过滤 + rerank + fallback
│       ├── generation/
│       │   ├── prompts.py           # 四段式模板
│       │   ├── aligner.py           # 证据对齐（条款映射）
│       │   └── generator.py
│       ├── router/
│       │   ├── rules.py             # 规则路由
│       │   └── classifier.py        # 小模型分类兜底
│       ├── security/
│       │   ├── permission.py        # 文档级/用户级过滤
│       │   ├── redactor.py          # 脱敏
│       │   └── audit.py
│       ├── observability/
│       │   ├── trace.py             # TraceContext
│       │   ├── logger.py            # JSONL Formatter
│       │   └── store.py             # SQLite 持久化
│       ├── api/
│       │   └── server.py            # FastAPI
│       └── dashboard/
│           ├── app.py               # Streamlit 入口
│           └── pages/{01_overview,02_data,03_query_trace,04_ingestion_trace,05_eval}.py
├── scripts/
│   ├── ingest.py
│   ├── query.py
│   ├── eval.py
│   └── run_dashboard.py
├── tests/
│   ├── conftest.py
│   ├── unit/
│   ├── integration/
│   ├── e2e/
│   └── fixtures/golden/
├── data/{raw,parsed,vectorstore}/
├── logs/
└── runs/            # trace.db + 评估结果
```

### 5.3 核心数据契约（`core/types.py`）

```python
@dataclass
class Document:
    doc_id: str
    file_type: str            # pdf / docx / xlsx / pptx / html / md
    title: str
    content: str
    metadata: dict            # 统一元数据（见下）
    page_count: int | None = None

@dataclass
class Chunk:
    chunk_id: str             # 稳定可复现（doc_id + 序号 + 结构路径 hash）
    doc_id: str
    content: str
    metadata: dict            # 透传统一元数据 + chunk 级字段
    # 法务关键元数据（metadata 中必有）：
    # chapter/section/clause_no/page_no/version/effective_date/
    # source_type/department/owner/access_policy/sensitive_level

@dataclass
class ChunkRecord:
    chunk: Chunk
    dense_vector: list[float] | None
    sparse_vector: dict[int, float] | None

@dataclass
class RetrievalResult:
    chunk_id: str
    doc_id: str
    content: str
    score: float
    metadata: dict
    source: str               # dense / sparse / hybrid
```

**统一元数据字段（法务必需）**：`doc_id, file_type, title, chapter, section, clause_no, page_no, version, effective_date, source_type, department, owner, access_policy, sensitive_level, related_terms`。

### 5.4 可插拔组件接口契约

> 所有 Base 类仅声明行为，不含任何具体后端依赖。实现类的第三方依赖（如 `chromadb`、`openai`）延迟到 import 时加载，缺依赖时给出清晰报错。

```python
# libs/llm/base.py
class BaseLLM(ABC):
    @abstractmethod
    def complete(self, messages: list[dict], **kwargs) -> str: ...
    # messages: [{"role": "system"|"user"|"assistant", "content": str}]

# libs/embedding/base.py
class BaseEmbedding(ABC):
    @property
    @abstractmethod
    def dimension(self) -> int: ...
    @abstractmethod
    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...  # 默认=embed_texts[0]

# libs/reranker/base.py
class BaseReranker(ABC):
    @abstractmethod
    def rerank(self, query: str, candidates: list[RetrievalResult], top_n: int) -> list[RetrievalResult]: ...
    # 返回重排后按分数降序、截断 top_n

# libs/vectorstore/base.py
class BaseVectorStore(ABC):
    @abstractmethod
    def upsert(self, records: list[ChunkRecord]) -> None: ...
    @abstractmethod
    def query(self, query_vector: list[float], top_k: int,
              filters: dict | None = None) -> list[RetrievalResult]: ...
    @abstractmethod
    def get_by_ids(self, chunk_ids: list[str]) -> list[ChunkRecord]: ...
    @abstractmethod
    def delete(self, doc_id: str) -> None: ...
    @abstractmethod
    def count(self) -> int: ...
    @abstractmethod
    def list_collections(self) -> list[str]: ...

# libs/splitter/base.py
class BaseSplitter(ABC):
    @abstractmethod
    def split(self, document: Document) -> list[Chunk]: ...

# libs/evaluator/base.py
class BaseEvaluator(ABC):
    @abstractmethod
    def evaluate(self, dataset: list[EvalSample]) -> EvalResult: ...
```

**工厂模式（六类组件统一形态）**：

```python
class LLMFactory:
    _registry: dict[str, type[BaseLLM]] = {
        "openai_compatible": OpenAICompatibleLLM,
        "azure": AzureLLM,
        "ollama": OllamaLLM,
        "mock": MockLLM,
    }
    @classmethod
    def create(cls, cfg: dict) -> BaseLLM:
        provider = cfg.get("provider", "openai_compatible")
        if provider not in cls._registry:
            raise UnknownProviderError("llm", provider, list(cls._registry))
        return cls._registry[provider](**cfg)
```

`EmbeddingFactory / RerankerFactory / VectorStoreFactory / SplitterFactory / EvaluatorFactory` 结构一致。

### 5.5 配置 schema（`config/settings.yaml`）

```yaml
app:
  name: legal-rag
  env: dev                    # dev | prod

llm:
  provider: openai_compatible # openai_compatible | azure | ollama | mock
  model: deepseek-chat
  base_url: https://api.deepseek.com/v1
  api_key_env: DEEPSEEK_API_KEY
  temperature: 0.0
  max_tokens: 2048

embedding:
  provider: local_bge         # local_bge | openai | azure | ollama
  model: BAAI/bge-m3
  dimension: 1024
  device: cuda                # cuda | cpu

reranker:
  provider: cross_encoder     # cross_encoder | llm | none
  model: BAAI/bge-reranker-v2-m3
  top_n: 10
  timeout_s: 30

vectorstore:
  provider: chromadb          # chromadb | faiss | milvus
  persist_dir: data/vectorstore
  collection: legal_contracts

splitter:
  provider: structure         # structure | recursive | table | fixed
  chunk_size: 800
  chunk_overlap: 100

evaluator:
  provider: ragas             # ragas | legal | custom
  llm_judge: deepseek-chat

observability:
  trace: true
  log_dir: logs/
  db_path: runs/trace.db
  dashboard_port: 8501

retrieval:
  top_k_recall: 50
  top_k_rerank: 10
  top_k_final: 5
  rrf_k: 60

security:
  enable_permission_filter: true
  enable_redaction: true
  audit_log: true
```

### 5.6 数据流设计

#### 5.6.1 Ingestion 链路

`Load → Clean → Split → Enrich(metadata) → Encode(dense+sparse) → Upsert(VectorStore + BM25)`

- **Loader**：PDF 走 MinerU（无 OCR）；Word/Excel/PPT/HTML 各自解析，保留标题/章节/表格/层级。
- **Cleaner**：去导航栏、页脚、噪声；保留条款号与表格结构。
- **Chunker**：优先 `structure`（按章/节/条/款边界切），超长段落回退 `recursive`，表格独立 `table`。
- **MetadataEnricher**：注入统一元数据（版本/部门/权限/敏感级）。
- **Encoder**：Dense（embedding 批量）+ Sparse（jieba 分词 + 词频，构建 BM25 倒排 + IDF）。
- **Upsert**：`chunk_id` 稳定生成，幂等写入（重复摄取不产生重复数据）。

#### 5.6.2 Query 链路

`QueryProcessor → Dense+Sparse 召回 → RRF 融合 → 权限/版本过滤 → Rerank → 证据对齐 → 生成四段式回答`

- **QueryProcessor**：中文分词、关键词提取、解析 metadata filter 语法。
- **召回**：Dense（向量）与 Sparse（BM25）并行，各自 Top-k。
- **RRF**：融合两路结果（`k` 可配）。
- **过滤**：按用户权限 + 版本有效性过滤（Security 层）。
- **Rerank**：Cross-Encoder 精排 Top-n；失败回退 `NoneReranker`（保持原始排序）。
- **生成**：EvidenceAligner 将命中 chunk 映射到条款/章节，注入 Prompt；LLM 输出四段式：`结论 / 依据 / 证据来源 / 不确定性说明`。

### 5.7 可观测性架构

```python
# observability/trace.py
class TraceContext:
    def __init__(self, name: str, trace_type: str, **meta): ...
    def __enter__(self) -> "TraceContext": ...
    def __exit__(self, exc_type, exc, tb): ...   # 结束时写 span 到 logger + store
    def add_event(self, key: str, value: Any) -> None: ...
    def finish(self, status: str = "ok") -> dict: ...   # 返回 span dict
```

- 每个 span：`trace_id, span_id, parent_id, name, type, start_ts, end_ts, elapsed_ms, inputs, outputs, metadata, status, error`。
- **JSONL Logger**：`logging` 自定义 Formatter，每行一个 JSON 事件，字段含 `trace_id`，落盘 `logs/`。
- **SQLite Store**：span 落表供 Dashboard 聚合查询（`runs/trace.db`）。
- 打点范围：Ingestion 五阶段（load/split/enrich/encode/upsert）+ Query 五阶段（process/recall/rrf/filter+rerank/generate）。

### 5.8 权限与安全架构

> 三者定位：**权限**回答「谁能看到什么」（检索层拦截，多层纵深防御）；**脱敏**回答「看得到的内容能露出多少」（输出层处理，不破坏依据可追溯）；**审计**回答「谁在何时做了什么」（append-only，独立存储）。三者通过 `trace_id` 打通：一次问答 = 一条 trace（技术诊断）+ 若干审计记录（合规证据）。

#### 5.8.1 用户上下文与数据模型

```python
# 用户上下文：来自应用层认证（私有化对接 SSO/LDAP），注入每次检索/生成调用
@dataclass
class User:
    user_id: str
    roles: list[str]            # ["legal", "contract_manager", ...]
    departments: list[str]      # 所属部门
    clearance_level: int        # 涉密阈值，与 chunk 的 sensitive_level 对齐
```

每个 chunk 元数据携带权限字段：`department / owner / access_policy / sensitive_level`（见 5.3 统一元数据）。

#### 5.8.2 权限过滤（三层纵深防御）

> **核心正确性**：不能只在生成层拦——否则无权限内容已进 prompt = 泄露。必须三层各拦一次。

```python
# security/permission.py
class PermissionFilter:
    def build_filter(self, user: User) -> dict:
        """① 检索前 pre-filter：转成向量库 metadata filter，源头拦截"""
        return {"$and": [
            {"department": {"$in": user.departments}},
            {"sensitive_level": {"$lte": user.clearance_level}},
        ]}

    def is_allowed(self, chunk_meta: dict, user: User) -> bool:
        """② 召回后 post-filter：BM25 稀疏召回绕道的兜底"""
        return (chunk_meta["department"] in user.departments
                and chunk_meta["sensitive_level"] <= user.clearance_level)

    def filter(self, candidates, user) -> list:
        return [c for c in candidates if self.is_allowed(c.metadata, user)]
```

三个拦截点：

1. **检索前（pre-filter）**——`VectorStore.query(..., filters=build_filter(user))`，无权限内容**不进候选**。
2. **召回后（post-filter）**——RRF 融合后、rerank 前再滤。**必须留**：BM25 走自己的倒排索引，不一定支持向量库 metadata filter，是绕过点（D6 任务硬性要求）。
3. **生成前（pre-generation）**——`EvidenceAligner` 把命中 chunk 映射为引用时，对每条引用来源做最终 `is_allowed` 校验，兜住漏网。

**防越权追问**：多轮对话中最常见攻击是「上一轮有权限的内容，下一轮换问法逼出」。对策：

- 每轮检索都**重新** `build_filter(user)`，绝不缓存「上一轮过滤结果」。
- 检索上下文不跨用户缓存：按 `(user_id, query)` 隔离。
- 会话状态只存 `user_id` + 元信息，**不存**已授权 chunk 内容。

#### 5.8.3 脱敏（输出层处理）

```python
# security/redactor.py
class Redactor:
    PATTERNS = {                       # 正则规则
        "phone":   r"1[3-9]\d{9}",
        "id_card": r"\d{17}[\dXx]",
        "bank":    r"\d{16,19}",
        "email":   r"[\w.+-]+@[\w-]+\.[\w.]+",
    }
    KEYWORDS = ["成本价", "报价", "供应商名单", "薪酬", "保证金", ...]  # 商业秘密关键词表

    def detect(self, text: str) -> list[RedactionRecord]: ...
    def redact(self, text: str) -> tuple[str, list[RedactionRecord]]:
        """返回 (脱敏后文本, 脱敏记录)。脱敏记录写入审计，保证可回溯。"""
```

**关键决策：脱敏发生在输出层，不在入库前。**

- ❌ 入库前脱敏 → 破坏原文，法务依据无法精确追溯。
- ✅ 存储原文 + 打标（`sensitive_level`）；真正敏感 chunk 靠权限层挡（无权者检索不到），脱敏处理「有权但含 PII/商业秘密」的展示场景（跨部门共享、导出报告）。

落点：`AnswerGenerator` 输出 → `Redactor.redact()` → 返回用户；`RedactionRecord` 同步写入审计。可选 NER（人名/机构）作为规则之上的增强。

#### 5.8.4 审计（append-only，不可篡改）

```python
# security/audit.py
class AuditLogger:
    def log_query(self, user, question, answer, citations, trace_id): ...
    def log_access(self, user, chunk_ids, action): ...       # 访问/检索
    def log_block(self, user, reason, trace_id): ...         # 权限拦截
    def log_redaction(self, user, records, trace_id): ...    # 脱敏
```

- **记录三类事件**：查询（问题/答案/引用）、访问（检索了哪些 chunk）、拦截（为什么拦）。
- **存储**：MVP 用 append-only SQLite（`runs/audit.db`），每条记录带 `prev_hash = sha256(上一条)` 形成哈希链，篡改可检测；生产换独立审计库 / WORM 存储 / 对接企业日志系统。
- 每条必含：`timestamp, user_id, action, target, trace_id, result, reason`。

**trace（技术诊断） vs 审计（合规证据）分工**：

| | Trace | Audit |
|--|-------|-------|
| 目的 | 排查召回/生成问题 | 合规、举证 |
| 内容 | 内部中间态（RRF 分数、候选、耗时） | 谁/何时/做了什么/结果 |
| 要求 | 可查可删 | append-only、不可篡改 |
| 关联 | 共享 `trace_id`，分库存放 | |

### 5.9 路由与生成架构

- `router/rules.py`：规则优先（关键词/文件类型/用户角色 → 目标库），如「合同问题 → 合同库」。
- `router/classifier.py`：小模型分类兜底（问题类型：合同/制度/风控/审批流程；是否多库联合；是否追问）。
- `generation/`：证据对齐 + 四段式输出模板（`prompts.py` 定义模板，可配置）。

---

## 6. 项目排期

> **排期原则**：
> - 严格按第 5.2 节目录树交付，每步在文件系统产生可见变化。
> - 每个子任务（≈1h）给出「验收标准 + 测试方法」，TDD 落地。
> - **先打通主闭环**（Ingestion → Retrieval → 生成），再补齐默认实现与观测/评估。
> - 外部依赖可 Mock：单测用 Fake，集成测试开真实后端（可选）。
> - 状态标记：`[ ]` 未开始 | `[~]` 进行中 | `[x]` 已完成。

### 阶段总览

1. **阶段 A：工程骨架与测试基座** — 可运行、可配置、可测试骨架。
2. **阶段 B：可插拔层（接口 + 工厂 + 默认可运行实现）** — 把「可替换」变成代码事实。
3. **阶段 C：Ingestion Pipeline** — 离线摄取跑通（文档→分块→编码→入库）。
4. **阶段 D：Retrieval** — 在线召回跑通（Dense+Sparse+RRF+可选 Rerank）。
5. **阶段 E：生成与路由** — 四段式回答 + 路由 + Web API。
6. **阶段 F：权限与安全** — 权限过滤、脱敏、审计。
7. **阶段 G：可观测性（Trace + 日志）** — TraceContext、JSONL、SQLite、双链路打点。
8. **阶段 H：Streamlit 本地 Dashboard** — 五页面本地管理平台。
9. **阶段 I：评估体系** — RAGAS + 法务扩展指标 + Golden 回归基线。
10. **阶段 J：端到端验收与文档收口** — E2E、README、部署文档、全链路验收。

### 进度跟踪表

#### 阶段 A：工程骨架与测试基座

| 任务 | 任务名称 | 状态 | 备注 |
|------|---------|------|------|
| A1 | 初始化目录树与最小可运行入口 | [x] | 目录结构、pyproject.toml、.env.example、`config/settings.yaml` |
| A2 | 引入 pytest 并建立测试目录约定 | [x] | pytest 配置、tests/{unit,integration,e2e,fixtures}、冒烟测试 |
| A3 | 配置加载与校验（Settings） | [x] | settings.py 加载/校验/默认值 + 单测 |

#### 阶段 B：可插拔层（接口 + 工厂 + 默认可运行实现）

| 任务 | 任务名称 | 状态 | 备注 |
|------|---------|------|------|
| B1 | LLM 抽象接口与工厂 | [x] | BaseLLM + LLMFactory + MockLLM |
| B2 | Embedding 抽象接口与工厂 | [x] | BaseEmbedding + EmbeddingFactory |
| B3 | Splitter 抽象接口与工厂 | [x] | BaseSplitter + SplitterFactory |
| B4 | VectorStore 抽象接口与工厂 | [x] | BaseVectorStore + VectorStoreFactory |
| B5 | Reranker 抽象接口与工厂（含 None 回退） | [x] | BaseReranker + RerankerFactory + NoneReranker |
| B6 | Evaluator 抽象接口与工厂 | [x] | BaseEvaluator + EvaluatorFactory |
| B7.1 | OpenAI 兼容 LLM 实现 | [x] | OpenAICompatibleLLM（DeepSeek/Qwen/vLLM） |
| B7.2 | Azure / Ollama LLM 实现 | [x] | AzureLLM + OllamaLLM |
| B7.3 | 本地 BGE Embedding 实现 | [x] | LocalBGEEmbedding（sentence-transformers） |
| B7.4 | OpenAI/Azure/Ollama Embedding 实现 | [x] | OpenAIEmbedding + AzureEmbedding + OllamaEmbedding |
| B7.5 | StructureSplitter 实现 | [x] | 章/节/条/款结构切分（法务主方案） |
| B7.6 | Recursive/Table/Fixed Splitter 实现 | [x] | 兜底分块 |
| B7.7 | ChromaDB VectorStore 实现 | [x] | ChromaStore + roundtrip 验证 |
| B7.8 | FAISS VectorStore 实现 | [x] | FaissStore |
| B7.9 | Cross-Encoder Reranker 实现 | [x] | CrossEncoderReranker（bge-reranker） |
| B7.10 | LLM Reranker 实现 | [x] | LLMReranker + prompt 模板 |

#### 阶段 C：Ingestion Pipeline

| 任务 | 任务名称 | 状态 | 备注 |
|------|---------|------|------|
| C1 | 定义核心数据契约 | [x] | Document/Chunk/ChunkRecord/RetrievalResult |
| C2 | 文件完整性检查与去重 | [x] | SHA256 |
| C3 | PDF Loader（MinerU，无 OCR） | [x] | 保留标题/章节/条款/表格/页码 |
| C4 | Word/Excel/PPT/HTML Loader | [x] | 多格式解析 |
| C5 | 文档清洗 | [x] | 去导航栏/页脚/噪声 |
| C6 | Splitter 集成（结构优先 + 回退） | [x] | DocumentChunker |
| C7 | 元数据增强 | [x] | 注入统一元数据（版本/部门/权限/敏感级） |
| C8 | DenseEncoder | [x] | 批量 embedding |
| C9 | SparseEncoder + BM25Indexer | [x] | jieba 中文分词 + 倒排 + IDF |
| C10 | VectorUpserter（幂等） | [x] | 稳定 chunk_id + 幂等写入 |
| C11 | Pipeline 编排（MVP 串起来） | [x] | 完整摄取链路 |
| C12 | 脚本入口 ingest.py | [x] | CLI + 文件发现 + skip |

#### 阶段 D：Retrieval

| 任务 | 任务名称 | 状态 | 备注 |
|------|---------|------|------|
| D1 | QueryProcessor | [x] | 中文分词 + 关键词提取 + filter 语法 |
| D2 | DenseRetriever | [x] | 调用 VectorStore.query |
| D3 | SparseRetriever（BM25） | [x] | BM25 查询 |
| D4 | RRF Fusion | [x] | 加权融合 + 确定性输出 |
| D5 | HybridSearch 编排 | [x] | 并行检索 + 优雅降级 |
| D6 | Rerank 编排（权限/版本过滤 + 回退） | [x] | CoreReranker + fallback |
| D7 | 脚本入口 query.py | [x] | CLI 查询 + verbose 输出 |

#### 阶段 E：生成与路由

| 任务 | 任务名称 | 状态 | 备注 |
|------|---------|------|------|
| E1 | 四段式 Prompt 模板 | [x] | 结论/依据/来源/不确定性 |
| E2 | EvidenceAligner（证据对齐） | [x] | chunk → 条款/章节映射 |
| E3 | AnswerGenerator | [x] | LLM 生成 + 引用注入 |
| E4 | Router（规则 + 小模型分类兜底） | [x] | 问题分类 + 目标库选择 |
| E5 | FastAPI 问答接口 | [x] | server.py + 四段式返回 |

#### 阶段 F：权限与安全

| 任务 | 任务名称 | 状态 | 备注 |
|------|---------|------|------|
| F1 | User 上下文模型与权限字段校验 | [x] | `security/` User dataclass + chunk 元数据权限字段校验 |
| F2 | PermissionFilter 三层过滤 | [x] | pre-filter + post-filter + pre-generation，单测覆盖三拦截点 |
| F3 | Redactor 识别与脱敏 | [x] | 正则 + 关键词 + 可选 NER，返回 RedactionRecord |
| F4 | AuditLogger（append-only + 哈希链） | [x] | 三类事件 + `prev_hash` 哈希链 |
| F5 | Query 链路安全接线 | [x] | D6 过滤 / 生成脱敏 / 审计落点集成 |
| F6 | 防越权追问 | [x] | 多轮权限持续校验 + 上下文不跨用户缓存 |

#### 阶段 G：可观测性（Trace + 日志）

| 任务 | 任务名称 | 状态 | 备注 |
|------|---------|------|------|
| G1 | TraceContext（span + 耗时 + 状态） | [x] | trace.py |
| G2 | JSONL 结构化日志 | [x] | 自定义 Formatter |
| G3 | SQLite trace 持久化 | [x] | store.py |
| G4 | Query 链路打点 | [x] | 五阶段 trace 注入 |
| G5 | Ingestion 链路打点 | [x] | 五阶段 trace 注入 |

#### 阶段 H：Streamlit 本地 Dashboard

| 任务 | 任务名称 | 状态 | 备注 |
|------|---------|------|------|
| H1 | Dashboard 骨架 + 导航 | [x] | app.py + 多页面 |
| H2 | 系统总览页 | [x] | KPI 指标 |
| H3 | 数据浏览页 | [x] | 文档/分块/元数据 |
| H4 | Query 追踪页 | [x] | 单条问答完整链路 |
| H5 | Ingestion 追踪页 | [x] | 摄取进度/耗时 |
| H6 | 评估面板页 | [x] | 指标展示与对比 |

#### 阶段 I：评估体系

| 任务 | 任务名称 | 状态 | 备注 |
|------|---------|------|------|
| I1 | Golden 测试集构建 | [x] | 合同/制度/风控/案例/反例 |
| I2 | RagasEvaluator 接线 | [x] | Faithfulness/Relevancy/Recall/Precision |
| I3 | 法务扩展指标 | [x] | 引用率/条款命中率/幻觉率 |
| I4 | EvalRunner + 报告生成 | [x] | 离线评测 + 报告 |
| I5 | 回归基线建立 | [x] | 防回归 |

#### 阶段 J：端到端验收与文档收口

| 任务 | 任务名称 | 状态 | 备注 |
|------|---------|------|------|
| J1 | E2E 测试（API + Dashboard 冒烟） | [x] | 全链路验收 |
| J2 | README + 部署文档 | [x] | 开箱即用 + 可复现 |
| J3 | 全链路验收 | [x] | 可运行、可配置、可替换、可观测、可审计 |

---

## 7. 未来路线

### 7.1 阶段演进（对齐 plan.md）

- **阶段一：能力验证** — 选定 1 个法务场景，最小可用 RAG demo，验证结构化解析与召回，建立基线评测。
- **阶段二：工程增强** — 接入多格式文档、权限过滤与版本管理、rerank 与混合检索、评测闭环。
- **阶段三：稳定性增强** — 接入更多法务知识库，优化高风险问题，完善审计与可观测性，提升依据一致性。
- **阶段四：企业应用扩展** — 多部门权限、多租户、更强审计治理、接入法务 workflow。

### 7.2 扩展方向

| 方向 | 说明 |
|------|------|
| Embedding 领域微调 | 用法务合同/制度/规则问答对小规模微调 BGE，增强法务术语/同义词/条款语义 |
| 更多 VectorStore | Milvus/Qdrant（企业级大规模） |
| 更多 Reranker | ColBERT、混合精排 |
| 多模态 | 合同扫描件图片、表格结构理解（暂不做 OCR，走 Vision 模型） |
| 多租户 | 租户级隔离与权限 |
| 知识图谱 | 条款/主体/义务关系图谱增强推理 |

### 7.3 风险与待定

| 风险 | 应对 |
|------|------|
| MinerU 对复杂表格/条款编号解析不稳定 | 建立解析质量回归集，C5 清洗 + 结构校验兜底 |
| 本地 BGE/rerank 对法务术语覆盖不足 | 7.2 领域微调路线 |
| 权限模型复杂（部门×角色×敏感级） | 先落 MVP 简单矩阵，逐步扩展 |
| 中文 BM25 分词对条款号（第 X 条）敏感 | jieba 自定义词典 + 条款号正则保留 |

---

> **结论**：以法务文档为核心，以条款/章节结构化处理为核心工程，以混合检索 + rerank 为召回核心，以证据对齐 + 权限控制 + 可审计为生成与安全核心，以 RAGAS 为评测主线；六类组件全可插拔，可观测性全本地（Streamlit）。

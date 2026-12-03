
# RAG Quest — Enterprise Intelligence & Investigation System

An evidence-grounded Retrieval-Augmented Generation (RAG)
system designed for enterprise investigations across multiple
structured and unstructured data sources.

## Overview

RAG Quest enables users to investigate enterprise events,
financial irregularities, policy violations, security incidents,
and operational activities using natural-language questions.

The system retrieves relevant evidence, identifies relationships
between enterprise entities, and generates cited answers using
a locally hosted large language model.

## Key Features

- Hybrid retrieval using BM25 and semantic search
- Reciprocal Rank Fusion (RRF)
- Multi-hop evidence retrieval
- Entity identification and relationship expansion
- Read-only SQLite integration
- Semantic evidence reranking
- Local LLM inference using Qwen 2.5 7B
- Real-time answer streaming
- Original source citation mapping
- Citation ID validation
- Interactive evidence explorer
- Downloadable investigation reports
- Performance monitoring
- Local web-based interface

## Dataset Statistics

| Component | Count |
|---|---:|
| Knowledge records | 52,266 |
| SQLite tables | 11 |
| Indexed entities | 520 |
| Email messages | 200 |
| Slack messages | 650 |
| PDF documents | 20 |
| Embedding dimensions | 384 |

## System Architecture

    User Question
          |
          v
    Hybrid Retrieval
    (BM25 + Semantic Search)
          |
          v
    Reciprocal Rank Fusion
          |
          v
    Entity Identification
          |
          v
    Multi-Hop Retrieval + SQL Expansion
          |
          v
    Evidence Reranking
          |
          v
    Context Construction
          |
          v
    Qwen 2.5 7B through Ollama
          |
          v
    Citation Validation and Mapping
          |
          v
    Investigation Report

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.11 | Core implementation |
| SQLite | Structured enterprise data |
| Rank-BM25 | Lexical retrieval |
| FastEmbed | Semantic embeddings |
| BAAI/bge-small-en-v1.5 | Embedding model |
| NumPy | Vector similarity |
| ONNX Runtime | Embedding inference |
| Qwen 2.5 7B | Answer generation |
| Ollama | Local LLM hosting |
| PyPDF | PDF extraction |
| Python-docx | DOCX extraction |
| HTML, CSS, JavaScript | Web interface |
| Python HTTP Server | Local backend |

## Project Structure

    RAG_Quest/
    ├── app.py
    ├── ingest.py
    ├── inspect_dataset.py
    ├── retriever.py
    ├── semantic_retriever.py
    ├── hybrid_retriever.py
    ├── sql_engine.py
    ├── multihop_retriever.py
    ├── rag_engine.py
    ├── requirements.txt
    ├── README.md
    └── .gitignore

The dataset, processed corpus, generated embeddings,
virtual environment, and model weights are excluded
from version control.

## Installation

### 1. Python Environment

Python 3.11 is recommended.

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

### 2. Dataset Setup

Download the official competition dataset from:

https://github.com/Application-Club-MNNIT/mwi_dataset

Extract the dataset into the project root and name the
directory `dataset`.

The expected directory structure is:

    dataset/
    ├── database/
    ├── documents/
    ├── emails/
    ├── logs/
    └── slack/

### 3. Data Ingestion

```bash
python inspect_dataset.py
python ingest.py
```

The ingestion pipeline extracts information from documents,
emails, Slack messages, SQLite tables and logs, converting
them into a unified searchable knowledge corpus.

### 4. Generate Semantic Embeddings

```bash
python semantic_retriever.py
```

The semantic retriever generates and stores embeddings
locally. Initial embedding generation can take several
minutes depending on available hardware.

Saved embeddings are reused on subsequent runs.

### 5. Local Language Model

Install Ollama from:

https://ollama.com/download

Download the language model:

```bash
ollama pull qwen2.5:7b
```

Verify installation:

```bash
ollama list
```

Ensure Ollama is running and its local API is available
at port 11434.

## Running the Application

### Command-Line Interface

```bash
python rag_engine.py
```

### Web Interface

```bash
python app.py
```

Open the following address in your browser:

http://127.0.0.1:8501

The interface supports natural-language investigations,
streaming answers, evidence inspection, performance metrics,
and report downloads.

## Citation Format

The system preserves original enterprise source references.

Examples:

- `[SQL: payouts:PAY-8801]`
- `[EMAIL: EM-0014]`
- `[SLACK: SL-0197]`
- `[DOC: Cloud_Configuration_Standard.pdf#p2]`

Generated evidence IDs are mapped back to their original
source citations.

Citation validation checks whether referenced evidence IDs
exist in the supplied context. It does not independently
prove that every generated claim is factually supported.

## Preliminary Evaluation

The system was tested on financial and security
investigation questions provided as competition examples.

| Investigation | Observation |
|---|---|
| Financial irregularity | Correct creator, payout and approving authority identified |
| Security incident | Correct storage bucket, exposed files and policy section identified |
| Frontend integration | Successful answer generation through local web interface |
| Citation mapping | Individual and grouped evidence IDs supported |

### Observed Performance

| Metric | Original | Optimized |
|---|---:|---:|
| Security question execution | 229.19s | 173.87s |
| Context characters | 22,893 | 15,768 |
| Time reduction | - | 24.14% |

These measurements represent individual local test runs,
not average benchmark performance.

## Design Decisions

- Hybrid retrieval combines keyword matching with semantic
  relevance.
- Multi-hop retrieval connects related enterprise entities
  across multiple data sources.
- Read-only SQL access preserves the original database.
- Local inference avoids dependency on hosted LLM APIs.
- Evidence reranking prioritizes relevant context.
- Streaming improves visibility during answer generation.

## Limitations

- Local CPU inference can have substantial latency.
- Retrieval quality depends on evidence availability.
- Context reduction may omit relevant details.
- Citation ID validation is not full factual verification.
- Comprehensive unseen-question evaluation remains necessary.
- The web server is intended for local, single-user
  demonstration rather than production deployment.

## Future Improvements

- Cross-encoder evidence reranking
- Claim-level citation verification
- Adaptive context selection
- Improved inference acceleration
- Comprehensive benchmark evaluation
- Investigation history and advanced analytics

## Acknowledgements

- Application Club, MNNIT
- Official RAG Quest competition dataset
- Qwen
- Ollama
- FastEmbed
- BAAI embedding models

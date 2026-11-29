# Local RAG Chatbot (LM Studio)

A terminal chatbot that answers questions from your own PDF files. The chat model and the embedding model run locally in LM Studio. The text is stored in ChromaDB, a database on your disk.

RAG (retrieval-augmented generation) means: find the relevant text first, then let the model answer from that text.

## How it works

**Ingest** (run once, and again when the PDFs change):

```
PDF -> pages (pypdf) -> token chunks (tiktoken) -> embeddings (LM Studio) -> ChromaDB
```

**Chat** (for each question):

1. **Rewrite.** The model turns the question and the recent history into one standalone search query. The first question has no history, so it is used as it is.
2. **Retrieve.** The query is embedded. ChromaDB returns the 5 closest chunks.
3. **Rerank.** A CrossEncoder (a model that scores the query and a chunk together) keeps the best 3.
4. **Answer.** The model gets the rules, the recent history, the 3 chunks and the question. It must answer only from the chunks. If the answer is not there, it replies `NOT_FOUND`.
5. **Retry.** On `NOT_FOUND`, the model writes a different query and the search runs again. There are at most 2 retries (3 searches in total).
6. **Give up.** If nothing is found, the reply is `I could not find this in the documents.`

## Requirements

| Item | Details |
|---|---|
| Python | 3.12 or newer (tested environment: 3.14.6) |
| [uv](https://docs.astral.sh/uv/) | Python package and project manager (installed here: 0.13.9) |
| [LM Studio](https://lmstudio.ai/download) | Runs the models and serves an OpenAI-compatible API |
| Chat model | `liquid/lfm2.5-1.2b` |
| Embedding model | `text-embedding-nomic-embed-text-v1.5@q8_0` |
| Disk space | About 1.4 GB for the Python environment, plus the models |
| Internet | For installation and the first run only (see [Offline use](#offline-use)) |

OCR (reading text from scanned images) is not supported. The PDFs must have selectable text.

## Setup

Run all commands from the project folder (the folder with `main.py`).

### 1. Install uv

On macOS with Homebrew:

```bash
brew install uv
```

### 2. Install the dependencies

```bash
uv sync
```

This creates `.venv/` and installs the versions locked in `uv.lock`.

### 3. Prepare LM Studio

1. Install LM Studio.
2. Download `liquid/lfm2.5-1.2b` (chat) and `nomic-embed-text-v1.5`, `Q8_0` version (embeddings).
3. Load both models.
4. Start the local server (Developer tab). The default address is `http://127.0.0.1:1234`.

Check that the server is up and note the exact model names:

```bash
curl http://127.0.0.1:1234/v1/models
```

### 4. Create the `.env` file

Create a file named `.env` in the project folder:

```dotenv
LOCAL_LLM_BASE_URL=http://127.0.0.1:1234/v1
LOCAL_LLM_MODEL=liquid/lfm2.5-1.2b
LOCAL_LLM_API_KEY=lm-studio
EMBEDDING_DEPLOYMENT_NAME=text-embedding-nomic-embed-text-v1.5@q8_0
```

All four variables are required.

| Variable | Meaning |
|---|---|
| `LOCAL_LLM_BASE_URL` | Address of the LM Studio server, ending in `/v1` |
| `LOCAL_LLM_MODEL` | Chat model name, as LM Studio lists it |
| `LOCAL_LLM_API_KEY` | `lm-studio` is a placeholder. The client needs a value |
| `EMBEDDING_DEPLOYMENT_NAME` | Embedding model name, as LM Studio lists it |


### 5. Ingest the PDFs

```bash
uv run main.py ingest
```

The two included PDFs give 21 chunks. The command ends with `Stored 21 chunks in <path>/chroma_db`.

### 6. Chat

```bash
uv run main.py chat
```

`uv run main.py` does the same, because `chat` is the default. If the index is empty, the program asks to ingest the PDFs first.

Type a question after `You:`. Type `exit` or `quit` to end (Ctrl+C or Ctrl+D at the prompt also work).

## Questions to try

| Type of test | Question |
|---|---|
| Known answer | `How much memory is left for the model on a 16 GB Mac Mini?` |
| Follow-up (ask right after the first) | `And what about macOS itself?` |
| Not in the documents | `What is the capital of France?` |

The documents say macOS keeps about 4 GB of 16 GB, which leaves 12 GB. 

## Reading the output

Each turn prints the same layout:

| Block | Content |
|---|---|
| `[USER INPUT]` | Your question |
| `[SEARCH ATTEMPT n]` | The search query, then each kept chunk with file, page, `rerank` score (higher is better) and `distance` (cosine distance, lower is closer) |
| `[FULL CONTEXT SENT TO LLM]` | The exact messages sent for the answer |
| `[LLM RESPONSE]` | The raw reply of the model |
| `[FINAL ANSWER]` | The answer, marked `found` or `not found` |

## Use your own PDFs

1. Copy your PDFs into the project folder.
2. Edit `pdf_paths` in [rag/config.py](rag/config.py).
3. Run `uv run main.py ingest` again.

Ingest deletes the old collection and builds it again from `pdf_paths`. PDFs removed from the list are removed from the index. The new text is embedded first, so the old index is kept if LM Studio is not running.

Run ingest again after you change a PDF, the embedding model or the chunk settings. Chat does not detect these changes.

## Settings

Tuning values are in [rag/config.py](rag/config.py).

| Setting | Default | Meaning | Re-ingest needed |
|---|---|---|---|
| `pdf_paths` | the two `KB` PDFs | Files to ingest | Yes |
| `chroma_path` | `chroma_db/` | Database folder | Yes |
| `collection_name` | `knowledge_base` | Name of the stored chunk set | Yes |
| `chunk_tokens` | 400 | Chunk size in tokens | Yes |
| `chunk_overlap` | 50 | Tokens shared by neighbouring chunks. Keep it smaller than `chunk_tokens` | Yes |
| `embed_batch_size` | 32 | Texts per embedding request | No |
| `top_k` | 5 | Chunks fetched from ChromaDB | No |
| `rerank_keep` | 3 | Chunks kept after reranking | No |
| `reranker_model` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | CrossEncoder model | No |
| `max_retries` | 2 | Extra searches after `NOT_FOUND` | No |
| `history_turns` | 3 | Past question and answer pairs kept | No |

## Offline use

Questions and documents are sent only to the address in `LOCAL_LLM_BASE_URL`. With the default address, they stay on your machine. 
Two files are downloaded from the internet when first needed:

- The reranker model, from Hugging Face (on the first search).
- The `cl100k_base` tokenizer file, used by tiktoken (on the first start).

## Practice notebook

[practice.ipynb](practice.ipynb) walks through each part of the code in small steps. Open it in VS Code, select the `.venv` kernel, and run the cells from top to bottom. It builds a temporary database and leaves `chroma_db/` unchanged. The model cells need the LM Studio server.




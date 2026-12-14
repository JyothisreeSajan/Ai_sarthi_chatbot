# AI Search Service (Sarthi chatbot)

RAG chatbot API. Answers questions from a Qdrant knowledge base using Vertex AI (Gemini), keeps chat history in Redis,
publishes every chat turn to Kafka, and a consumer saves those turns to Postgres.

```
Frontend ──► API (FastAPI :8000) ──► Qdrant :6333   (search)
                 │                ──► Redis  :6379   (session history)
                 │                ──► Vertex AI      (LLM + embeddings)
                 └─► Kafka :9092 (topic chat.turns) ──► Consumer ──► Postgres :5432 (chat_history)
```

Everything runs locally, without Docker.

---

## 1. Prerequisites

Linux, Python 3.10+ (3.12 used here), Java (for Kafka), and:

| Tool | Install |
|---|---|
| Redis | `sudo apt install redis-server` |
| Postgres | `sudo apt install postgresql` |
| Java | `sudo apt install default-jre` |
| Qdrant 1.20.3+ | Download the Linux binary from https://github.com/qdrant/qdrant/releases and unpack it to `~/qdrant/` |
| Kafka 4.x | Download from https://kafka.apache.org/downloads and unpack it to `/opt/kafka` |
| uv (optional) | https://docs.astral.sh/uv/ (or just use `python3 -m venv`) |

You also need a **Google service-account JSON** with Vertex AI access (ask the team).

---

## 2. Project setup (once)

```bash
git clone <repo-url>
cd Ai_sarthi_chatbot

# virtualenv + dependencies
uv venv --python 3.12 .venv          # or: python3 -m venv .venv
source .venv/bin/activate
uv pip install -r requirements.txt   # or: pip install -r requirements.txt
uv pip install -e .                  # makes the ai_search_service package importable
```

The first run downloads the `Qdrant/bm25` sparse-embedding model (fastembed), so the first start is slow.

### Environment file

```bash
cp .env.example .env
```

Then edit `.env`. The values that matter for local runs:

```
REDIS_URL=redis://localhost:6379/0
QDRANT_URL=http://localhost:6333
COLLECTION_NAME=kb_ai_master_embeddings

GOOGLE_APPLICATION_CREDENTIALS=/absolute/path/to/creds.json   # service-account file (keep it out of git)
GCP_PROJECT=<your-gcp-project>

AUTH_DISABLED=true                  # local only: skips token verification
USER_ID_HMAC_KEY=<random string>    # required. Generate: python -c "import secrets; print(secrets.token_hex(32))"

DATABASE_URL=postgresql://<user>:<password>@localhost:5432/ai_rag_chatbot

KAFKA_ENABLED=true                  # false = API works, but chat turns are not saved to Postgres
KAFKA_BOOTSTRAP_SERVERS=localhost:9092
KAFKA_TOPIC=chat.turns
```

`.env` and `*.json` are gitignored. Never commit them.

---

## 3. Infrastructure setup (once)

### Redis
```bash
sudo systemctl enable --now redis-server
redis-cli ping            # -> PONG
```

### Postgres
```bash
sudo systemctl enable --now postgresql
sudo -u postgres createuser --pwprompt <user>          # skip if the user exists
sudo -u postgres createdb -O <user> ai_rag_chatbot
```
Create the table (safe to run again). Use the venv:
```bash
source .venv/bin/activate
python -m ai_search_service.storage.db
psql "$DATABASE_URL" -c '\dt'      # -> chat_history   (export DATABASE_URL first, or paste the URL)
```

### Qdrant: load the knowledge-base snapshot
Get the snapshot (`kb_ai_master_embeddings-...snapshot`, 1.8 GB) from OneDrive as described in
[ingestion/QDRANT_SNAPSHOT_INSTRUCTIONS.md](ingestion/QDRANT_SNAPSHOT_INSTRUCTIONS.md), then:

```bash
# Terminal A: start Qdrant (run from ~/qdrant, it stores data in ./storage)
cd ~/qdrant && ./qdrant
```
```bash
# Terminal B: upload the snapshot (takes under a minute)
cd <folder-with-the-snapshot>
sha256sum -c *.sha256
curl -X POST "http://localhost:6333/collections/kb_ai_master_embeddings/snapshots/upload?priority=snapshot" \
     -F "snapshot=@<snapshot-file-name>.snapshot"

# verify: "status":"green" and "points_count":272108
curl http://localhost:6333/collections/kb_ai_master_embeddings
```
The data stays in `~/qdrant/storage`, so this is done only once.

### Kafka (KRaft mode, no Zookeeper)
Format the storage (once, and again if `log.dirs` is wiped; the default is under `/tmp`, so a reboot wipes it):
```bash
/opt/kafka/bin/kafka-storage.sh format -t $(/opt/kafka/bin/kafka-storage.sh random-uuid) -c /opt/kafka/config/server.properties
```
Start Kafka (see section 4), then create the topic once:
```bash
/opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 --create --topic chat.turns --partitions 1 --replication-factor 1
/opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 --list     # -> chat.turns
```

---

## 4. Running it: one terminal per command

Redis and Postgres run as system services, so they are already up. Start the rest **in this order**.
Terminals 3 and later need the venv: `source .venv/bin/activate`.

| # | Terminal | Command | Ready when |
|---|---|---|---|
| 1 | Qdrant | `cd ~/qdrant && ./qdrant` | log shows HTTP listening on 6333 |
| 2 | Kafka | `/opt/kafka/bin/kafka-server-start.sh /opt/kafka/config/server.properties` | `Kafka Server started` |
| 3 | API | `python main.py` | http://127.0.0.1:8000/ui opens the test page |
| 4 | Consumer | `python -m ai_search_service.consumer.main` | logs `received message` after a chat |
| 5 | Streamlit (optional) | `streamlit run frontend/app.py` | http://localhost:8501 |

Run terminals 3 to 5 from the repo root.

### Health checks
```bash
redis-cli ping                                                  # PONG
curl http://localhost:6333/collections/kb_ai_master_embeddings  # green, 272108 points
/opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 --list
psql "$DATABASE_URL" -c 'select count(*) from chat_history'     # grows after each chat
```

### Tests
```bash
pytest tests -q --ignore=tests/test_rag_eval.py    # test_rag_eval.py runs the RAGAS evaluation and needs Vertex AI
```

---

## 5. Troubleshooting

| Error | Cause / fix |
|---|---|
| `Failed to connect to localhost port 6333` | Qdrant isn't running. Start it (terminal 1). |
| `Unable to bootstrap from [('localhost', 9092...` | Kafka isn't running. Start it (terminal 2). |
| Kafka won't start, mentions `meta.properties` or cluster id | Storage was wiped. Run the `kafka-storage.sh format` command above. |
| `Address already in use` | Another process has the port: `ss -ltnp \| grep <port>`. |
| App exits at startup with a validation error | A required `.env` value is missing (`USER_ID_HMAC_KEY`, `REDIS_URL`, `QDRANT_URL`, `COLLECTION_NAME`, `GCP_PROJECT`). |
| Google auth / `DefaultCredentialsError` | `GOOGLE_APPLICATION_CREDENTIALS` is not an absolute path to an existing file. |
| `DATABASE_URL is not set` / connection refused | Fix `DATABASE_URL`, check `systemctl status postgresql`, and run `python -m ai_search_service.storage.db`. |
| Collection not found | Snapshot not loaded. Redo the Qdrant snapshot step. |

## Project layout

```
main.py                      API entrypoint (uvicorn)
src/ai_search_service/
  api.py                     FastAPI routes (/chat, /ui, ...)
  core/                      config (.env settings), Keycloak auth
  rag/                       agent (one Gemini call + search_courses tool), tools, retrieval, filters, links,
                             prompts, intent/route detection
  events/                    Kafka producer + event schema
  consumer/                  Kafka consumer -> Postgres
  storage/                   Redis session store, Postgres (chat_history)
frontend/                    Streamlit app + HTML test page
ingestion/                   Qdrant loading scripts and snapshot guide
tests/
```

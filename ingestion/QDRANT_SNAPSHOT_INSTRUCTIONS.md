##########################################################################################
# RESTORING THE QDRANT SNAPSHOT
##########################################################################################

**What this guide does**

- Loads the `kb_ai_master_embeddings` collection into Qdrant from a snapshot file.
- Works on your own computer (Option A) or on a Kubernetes node (Option B).
- When you're done, the collection holds **272,108 points**.

**How to use it**

- Everyone does Section 1 first.
- Then follow **either** Section 2 (your computer) **or** Section 3 (Kubernetes).
- If something fails, see Section 4.


##########################################################################################
# 1. BEFORE YOU START
##########################################################################################

## 1.1 Download the files

- From OneDrive, download both files into the same folder:
  - `kb_ai_master_embeddings-8084926281631292-2026-12-10-07-58-29-0.snapshot` is the collection (1.8 GB).
  - `kb_ai_master_embeddings-8084926281631292-2026-12-10-07-58-29-0.snapshot.sha256` is used to check the download.
- Keep the file names as they are.

## 1.2 Save the file name

- Open a terminal in that folder.
- Save the long file name once, so the later commands stay short.

macOS / Linux:

```bash
SNAPSHOT=kb_ai_master_embeddings-8084926281631292-2026-12-10-07-58-29-0.snapshot
```

Windows (PowerShell):

```powershell
$SNAPSHOT = "kb_ai_master_embeddings-8084926281631292-2026-12-10-07-58-29-0.snapshot"
```

## 1.3 Check the download

macOS / Linux:

```bash
shasum -a 256 -c $SNAPSHOT.sha256
```

- Expected result: `OK`

Windows (PowerShell):

```powershell
(Get-FileHash $SNAPSHOT -Algorithm SHA256).Hash
```

- Expected result: `0115A80E4A34E5758203FCB7AF96397457CF9064929BC41911B63A233BD55C49`
- If the check fails, download the file again.

## 1.4 Note for Windows users

- In all the commands below, type `curl.exe` instead of `curl`.
- Put each command on one line, without the `\` at the line ends.


##########################################################################################
# 2. OPTION A: ON YOUR COMPUTER
##########################################################################################

**Requirements**

- Docker Desktop, running
- About 4 GB of free disk space

## 2.1 Start Qdrant

```bash
docker run -d --name qdrant -p 127.0.0.1:6333:6333 -v qdrant_storage:/qdrant/storage qdrant/qdrant:v1.20.3
```

- If you have the project code, you can run `docker compose up -d` in the project folder instead.
- The data is kept in a Docker volume, so it survives restarts.

## 2.2 Load the snapshot

```bash
curl -X POST "http://localhost:6333/collections/kb_ai_master_embeddings/snapshots/upload?priority=snapshot" \
     -F "snapshot=@$SNAPSHOT"
```

- Takes under a minute.
- Expected result: `{"result":true,"status":"ok",...}`

## 2.3 Check it worked

```bash
curl http://localhost:6333/collections/kb_ai_master_embeddings
```

- Look for `"status":"green"` and `"points_count":272108`.
- You can also browse the collection at http://localhost:6333/dashboard.

## 2.4 Connect the chatbot

- Set these in your `.env` file:

```
QDRANT_URL=http://localhost:6333
QDRANT_API_KEY=
COLLECTION_NAME=kb_ai_master_embeddings
```


##########################################################################################
# 3. OPTION B: ON KUBERNETES
##########################################################################################

**Requirements**

- `kubectl` access to the namespace where Qdrant runs
- The name of the Qdrant service
- The Qdrant API key, if the server uses one
- Qdrant **version 1.20.3 or newer**
- Qdrant storage on a persistent volume, so the data survives pod restarts

**Important**

- These steps are for a **single-node** Qdrant.
- A multi-node cluster restores differently, so check with whoever runs the cluster first.

## 3.1 Connect to Qdrant

- Open a second terminal, start the port-forward below, and leave it running:

```bash
kubectl -n <namespace> port-forward svc/<qdrant-service> 6333:6333
```

- Use the port-forward, not an Ingress URL: an Ingress usually rejects uploads as large as 1.8 GB.

## 3.2 Check the Qdrant version

- Back in your first terminal:

```bash
QDRANT_API_KEY=<api-key>
curl -H "api-key: $QDRANT_API_KEY" http://localhost:6333/
```

- The version shown must be 1.20.3 or newer.

## 3.3 Load the snapshot

```bash
curl -X POST "http://localhost:6333/collections/kb_ai_master_embeddings/snapshots/upload?priority=snapshot" \
     -H "api-key: $QDRANT_API_KEY" \
     -F "snapshot=@$SNAPSHOT"
```

- Expected result: `{"result":true,"status":"ok",...}`
- On a slow connection, use 3.6 instead.

## 3.4 Check it worked

```bash
curl -H "api-key: $QDRANT_API_KEY" http://localhost:6333/collections/kb_ai_master_embeddings
```

- Look for `"status":"green"` and `"points_count":272108`.
- You can now stop the port-forward.

## 3.5 Connect the chatbot

- For an app running inside the cluster, set:

```
QDRANT_URL=http://<qdrant-service>.<namespace>.svc.cluster.local:6333
QDRANT_API_KEY=<api-key>
COLLECTION_NAME=kb_ai_master_embeddings
```

## 3.6 Optional: let Qdrant download the file

- Use this instead of 3.3 on a slow connection: the 1.8 GB doesn't pass through your machine.
- Put the snapshot somewhere the pod can download it with a direct link, such as a signed Google Cloud Storage or S3 URL.
- A regular OneDrive share link won't work, because it opens a web page instead of the file.
- Qdrant checks the checksum before restoring.

```bash
curl -X PUT "http://localhost:6333/collections/kb_ai_master_embeddings/snapshots/recover" \
     -H "api-key: $QDRANT_API_KEY" -H "Content-Type: application/json" \
     -d '{"location": "<download-url>", "priority": "snapshot",
          "checksum": "0115a80e4a34e5758203fcb7af96397457cf9064929bc41911b63a233bd55c49"}'
```


##########################################################################################
# 4. TROUBLESHOOTING
##########################################################################################

- **The checksum check fails:** download the file again.
- **"Connection refused":** Qdrant isn't running, or the port-forward has stopped.
- **"Unauthorized" or "403":** the API key is missing or wrong.
- **An error about the version or format:** the server is older than 1.20.3. Upgrade Qdrant.
- **The upload stops partway:** try again on a stable connection, or use 3.6.

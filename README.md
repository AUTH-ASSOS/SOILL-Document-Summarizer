# Summarization API

An AI-powered service that ingests multiple `.docx` review files and generates detailed, structured synthesis reports using the **Ministral-3-3B-Instruct** model.

## Quick Start Guide

### Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://gitlab.com/authmed-work/document-summarizer.git
   cd document-summarizer
   ```

2. **Configure environment variables:**
   ```bash
   cp .env.example .env
   ```
   Open `.env` in your editor and configure the following variables:
   ```env
   REPO_ID=unsloth/Ministral-3-3B-Instruct-2512-bnb-4bit (version used for testing)
   HF_TOKEN=your_token_here  # Optional for public models
   ```

3. **Build and launch with Docker:**
   ```bash
   docker compose up --build -d
   ```

---

## Usage

### Option 1: Web Interface

Open your browser and navigate to:
[http://localhost:8000](http://localhost:8000)

Drag and drop your `.docx` files directly into the UI to initiate summarization.

---

### Option 2: REST API

#### Step 1: Submit Documents
Upload one or more `.docx` files to start analysis.

* **Endpoint:** `POST /analyze`

```bash
curl -X POST http://localhost:8000/analyze \
  -F "files=@review1.docx" \
  -F "files=@review2.docx" \
  -F "files=@review3.docx"
```

**Response:**
```json
{
  "job_id": {job_id},
  "status": "queued",
  "message": "Generation under process. Query /status/{job_id} for updates."
}
```

#### Step 2: Check Status

* **Endpoint:** `GET /status/{job_id}`

```bash
curl http://localhost:8000/status/{job_id}
```

| Status Value | Description |
| :--- | :--- |
| `queued` | Waiting in processing queue |
| `processing` | AI model is actively generating summary |
| `completed` | Report is generated and ready for retrieval |
| `failed` | Processing encountered an error |

#### Step 3: Retrieve Results
Once the status returns `completed`, download or view the final report.

* **Endpoint:** `GET /result/{job_id}`

```bash
# Print summary to terminal
curl http://localhost:8000/result/{job_id}

# Save summary directly to a file
curl http://localhost:8000/result/{job_id} -o summary.txt
```
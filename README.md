# 🧠 NLP-Powered Log Analysis

Automatically detect failures, summarize errors, cluster root causes, and identify anomalies in application logs using NLP.

This project transforms raw logs into **human-readable explanations**, for example:

> “Most failures are caused by a NullPointerException in `UserService` line 174.”

Built for **SDET**, **QA**, **DevOps**, **SRE**, and **backend engineering** teams dealing with large or noisy logs.

---

## 🚀 Features

### ✅ Automatic Error Event Extraction

Detects groups of lines around `ERROR`, `Exception`, `CRITICAL`, etc.

### ✅ NLP Embeddings

Uses `sentence-transformers` to convert log text into vectors.

### ✅ Root-Cause Clustering

Groups similar errors (e.g., NullPointerException, timeouts, auth failures).

### ✅ Anomaly Detection

Flags rare/unusual log signatures with `IsolationForest`.

### ✅ AI Explanations

Generates summaries like:

> “Payment failures caused by timeout at PaymentGatewayClient.java:88.”

---

## 📂 Project Structure

```
nlp-log-analysis/
│
├── analyze_logs.py       # Main script
├── logs.txt              # Sample logs
└── README.md             # Project documentation
```

---

## 📦 Requirements

* Python 3.8+
* pip3
* macOS/Linux/Windows supported

Install dependencies:

```bash
pip3 install sentence-transformers scikit-learn transformers torch
```

If Torch fails:

```bash
pip3 install torch --index-url https://download.pytorch.org/whl/cpu
```

---

## 🛠️ How To Run

### 1. Clone or create a project folder

```bash
mkdir nlp-log-analysis
cd nlp-log-analysis
```

### 2. Create or replace `logs.txt`

Paste your logs inside.

### 3. Run the analyzer

```bash
python3 analyze_logs.py
```

### 4. Example Output

```
[INFO] Detected 6 events.
Embedding events...
Clustering events...
--- Cluster 0 (size=2) ---
Root-cause summary:
  → Null pointer in UserService at line 174
--- Cluster 1 ---
  → Payment gateway timeout
[ANOMALY] Kernel panic detected: OutOfMemoryError
```

---

## 🔍 How It Works

### 1️⃣ Event Extraction

Captures context around every:

* ERROR
* Exception
* CRITICAL
* FATAL

### 2️⃣ Embeddings

Model used:

```
all-MiniLM-L6-v2
```

### 3️⃣ Clustering

```
KMeans(n_clusters=5)
```

### 4️⃣ Anomaly Detection

```
IsolationForest(contamination=0.15)
```

### 5️⃣ Summarization

Models supported:

* `facebook/bart-large-cnn`
* `t5-small`

---

## 📝 Example logs.txt

```
2025-11-17 14:22:17 ERROR Failed to fetch user profile
java.lang.NullPointerException...
2025-11-17 14:23:04 ERROR Payment gateway timeout
java.net.SocketTimeoutException...
2025-11-17 14:24:28 CRITICAL SYSTEM FAILURE!!! Kernel panic...
```

---

## 🎯 Use Cases

* Automated test pipelines (Pytest, Playwright, Appium, Selenium)
* Backend microservice logs
* CI/CD pipeline debugging
* Production monitoring & alerting
* RCA (Root Cause Analysis) reporting

---

## 🤖 Extensions (Optional)

You can extend this project into:

* **FastAPI REST API**
* **Slack/Jira integration**
* **Docker container**
* **Pytest/Playwright plugin**
* **Grafana/ELK log enrichment**

Just request it and I’ll generate it.

---

## 📄 License

MIT License — free for commercial & personal use.

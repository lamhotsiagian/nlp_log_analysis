import re
from pathlib import Path
from collections import defaultdict

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from transformers import pipeline


# =========================
# 1. LOAD + CHUNK LOGS
# =========================

def load_logs(path: str):
    """Load the full log file and return a list of lines."""
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    return text.splitlines()


def is_error_line(line: str) -> bool:
    """
    Heuristic: treat lines containing ERROR/Exception/FATAL/CRITICAL as error lines.
    You can adjust patterns for your stack.
    """
    patterns = [r"\bERROR\b", r"\bException\b", r"\bFATAL\b", r"\bCRITICAL\b"]
    return any(re.search(p, line) for p in patterns)


def build_events(lines, pre_context: int = 8, post_context: int = 4):
    """
    Build log 'events' around error lines.
    Example: 8 lines before + error line + 4 lines after.

    Returns:
        List of dicts:
          {
            "id": int,
            "text": str,
            "start_idx": int,
            "end_idx": int
          }
    """
    events = []
    n = len(lines)
    event_id = 0

    for i, line in enumerate(lines):
        if is_error_line(line):
            start = max(0, i - pre_context)
            end = min(n, i + post_context + 1)
            event_text = "\n".join(lines[start:end]).strip()

            events.append({
                "id": event_id,
                "text": event_text,
                "start_idx": start,
                "end_idx": end
            })
            event_id += 1

    return events


# =========================
# 2. EMBEDDINGS
# =========================

def embed_events(events, model_name: str = "all-MiniLM-L6-v2"):
    """
    Convert each event text into a dense vector using sentence-transformers.
    """
    model = SentenceTransformer(model_name)
    texts = [e["text"] for e in events]
    embeddings = model.encode(texts, batch_size=16, show_progress_bar=True)
    return np.array(embeddings)


# =========================
# 3. CLUSTERING (ROOT-CAUSE GROUPING)
# =========================

def cluster_events(embeddings, n_clusters: int = 5):
    """
    Group events into clusters by similarity.

    Returns:
        labels: cluster id for each embedding
        kmeans: trained KMeans object
    """
    if embeddings.shape[0] < n_clusters:
        n_clusters = max(1, embeddings.shape[0])

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
    labels = kmeans.fit_predict(embeddings)
    return labels, kmeans


# =========================
# 4. ANOMALY DETECTION
# =========================

def detect_anomalies(embeddings, contamination: float = 0.1):
    """
    Use IsolationForest to find 'rare' events.

    Returns:
        anomaly_labels: -1 = anomaly, 1 = normal
        model: trained IsolationForest
    """
    iso = IsolationForest(
        n_estimators=100,
        contamination=contamination,
        random_state=42
    )
    iso.fit(embeddings)
    labels = iso.predict(embeddings)
    return labels, iso


# =========================
# 5. SUMMARIZATION
# =========================

def create_summarizer(model_name: str = "facebook/bart-large-cnn"):
    """
    Optional: create a summarization pipeline.
    If model can't be loaded (e.g., offline), returns None and we fall back.
    """
    try:
        summarizer = pipeline("summarization", model=model_name)
        return summarizer
    except Exception as e:
        print(f"[WARN] Could not init summarizer: {e}")
        return None


def summarize_text(summarizer, text: str, max_len: int = 64):
    """
    Summarize long log text into a short explanation.
    Example output:
    'App crashes due to NullPointerException in UserService at line 174.'
    """
    if summarizer is None:
        return (text[:200] + "...") if len(text) > 200 else text

    # Truncate to avoid hitting model max token length
    snippet = text[-2000:]
    result = summarizer(snippet, max_length=max_len, min_length=10, do_sample=False)
    return result[0]["summary_text"]


# =========================
# 6. MAIN ANALYSIS FUNCTION
# =========================

def analyze_logs(log_file: str, n_clusters: int = 5, contamination: float = 0.15):
    print(f"[INFO] Loading logs from: {log_file}")
    lines = load_logs(log_file)

    print("[INFO] Building events around error lines...")
    events = build_events(lines)
    if not events:
        print("[INFO] No error-like events found in logs.")
        return

    print(f"[INFO] Detected {len(events)} events.")

    print("[INFO] Embedding events...")
    embeddings = embed_events(events)

    print("[INFO] Clustering events (root-cause groups)...")
    cluster_labels, _ = cluster_events(embeddings, n_clusters=n_clusters)

    print("[INFO] Running anomaly detection...")
    anomaly_labels, _ = detect_anomalies(embeddings, contamination=contamination)

    summarizer = create_summarizer()

    # Attach cluster + anomaly labels
    for i, e in enumerate(events):
        e["cluster"] = int(cluster_labels[i])
        e["anomaly"] = int(anomaly_labels[i])

    # Group events by cluster
    clusters = defaultdict(list)
    for e in events:
        clusters[e["cluster"]].append(e)

    print("\n==============================")
    print(" ROOT-CAUSE CLUSTERS (SUMMARY)")
    print("==============================\n")

    for cid, evs in clusters.items():
        print(f"--- Cluster {cid} (size={len(evs)}) ---")

        # Combine some event texts from this cluster
        combined_text = "\n\n".join(e["text"] for e in evs[:5])
        root_cause = summarize_text(summarizer, combined_text, max_len=64)

        print(f"Root-cause summary:\n  -> {root_cause}")

        # Show one example snippet
        example = evs[0]["text"].replace("\n", " ")
        example_short = (example[:400] + "...") if len(example) > 400 else example
        print(f"Example log snippet:\n  {example_short}\n")

    print("\n==============================")
    print(" ANOMALOUS / RARE EVENTS")
    print("==============================\n")

    for e in events:
        if e["anomaly"] == -1:
            snippet = e["text"].replace("\n", " ")
            snippet_short = (snippet[:300] + "...") if len(snippet) > 300 else snippet
            print(f"[ANOMALY] Event {e['id']} (cluster={e['cluster']}): {snippet_short}")


if __name__ == "__main__":
    # Change to your own log file path
    log_path = "logs.txt"
    analyze_logs(log_path, n_clusters=5, contamination=0.15)

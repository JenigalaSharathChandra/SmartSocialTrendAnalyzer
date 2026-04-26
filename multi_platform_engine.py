import threading, queue, time, datetime, json, os, collections, asyncio, tempfile
import pandas as pd
from river import cluster
from sentence_transformers import SentenceTransformer
from transformers import pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
import spacy
from google import genai
from google.genai import types

# ==========================================
# 1. CONFIGURATION
# ==========================================
REDDIT_CLIENT_ID = os.environ.get("REDDIT_CLIENT_ID", "YOUR_ID_HERE")
REDDIT_CLIENT_SECRET = os.environ.get("REDDIT_CLIENT_SECRET", "YOUR_SECRET_HERE")
REDDIT_USER_AGENT = "script:social_pulse_analyzer:v1.0"
YOUTUBE_API_KEY = os.environ.get("YOUTUBE_API_KEY", "YOUR_KEY_HERE")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")

UPDATE_INTERVAL_SECONDS = 300
GEMINI_BATCH_SIZE = 5
MAX_DATA_ROWS_PER_PLATFORM = 1000
VOLUME_SPIKE_THRESHOLD = 2.0
EMOTION_SHIFT_THRESHOLD = 0.25
VALID_ENTITY_TYPES = {"ORG", "GPE", "PERSON"}

CONTROL_FILE = "stream_target.txt"
DATA_FILE = "live_cluster_data.csv"
SUMMARIES_FILE = "live_summaries.json"
ENTITIES_FILE = "live_entities.json"
AUTHORS_FILE = "live_authors.json"
ALERTS_FILE = "live_alerts.json"
EVENTS_FILE = "live_events.json"

GEMINI_MODEL = "gemini-3-flash-preview"
GEMMA_MODEL = "gemma-3-4b-it"
GEMINI_RETRY_INTERVAL = 900  # seconds before retrying Gemini after fallback

data_queue = queue.Queue()
target_settings = {"reddit": "technology", "youtube": "Winter Olympics 2026"}
_target_changed = threading.Event()  # Signals processor to reset state on keyword change
client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

# Model fallback state
_active_model = GEMINI_MODEL
_fallback_since = None  # timestamp when we switched to Gemma
_model_lock = threading.Lock()

# ==========================================
# 2. UTILITIES & DRIFT DETECTION
# ==========================================

def atomic_json_write(filepath, data):
    """Write JSON via temp file + rename to prevent dashboard reading partial data."""
    dir_name = os.path.dirname(filepath) or "."
    fd, tmp_path = tempfile.mkstemp(suffix=".tmp", dir=dir_name)
    try:
        with os.fdopen(fd, 'w') as f:
            json.dump(data, f)
        os.replace(tmp_path, filepath)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise

def prune_live_data():
    if os.path.exists(DATA_FILE):
        try:
            df = pd.read_csv(DATA_FILE)
            pruned = df.groupby('platform').apply(
                lambda g: g.tail(MAX_DATA_ROWS_PER_PLATFORM), include_groups=False
            ).reset_index(drop=True)
            if len(pruned) < len(df):
                pruned.to_csv(DATA_FILE, index=False)
        except: pass

_prev_cluster_sizes = {}
_prev_emotion_dist = {}

def check_for_drift(cluster_texts, cluster_emotions):
    """Multi-factor drift: fires alert only when volume spike (>=2x) AND
    emotion distribution shift (>=25pp) occur simultaneously per cluster.
    Single-factor triggers are logged as monitoring events only."""
    global _prev_cluster_sizes, _prev_emotion_dist
    alerts, events = [], []
    now = datetime.datetime.now().isoformat()

    print()
    print("=" * 70)
    print("  [DRIFT-ANALYZER]  Evaluating cluster drift across all windows")
    print("=" * 70)

    for cid, texts in cluster_texts.items():
        cur_size = len(texts)
        prev_size = _prev_cluster_sizes.get(cid, cur_size)
        volume_ratio = cur_size / max(prev_size, 1)
        volume_spike = volume_ratio >= VOLUME_SPIKE_THRESHOLD

        emo_counts = collections.Counter(cluster_emotions.get(cid, []))
        total = sum(emo_counts.values()) or 1
        cur_dist = {e: c / total for e, c in emo_counts.items()}
        prev_dist = _prev_emotion_dist.get(cid, cur_dist)

        max_shift, shifted_emotion = 0.0, None
        for emo in set(list(cur_dist) + list(prev_dist)):
            delta = abs(cur_dist.get(emo, 0) - prev_dist.get(emo, 0))
            if delta > max_shift:
                max_shift, shifted_emotion = delta, emo
        sentiment_shift = max_shift >= EMOTION_SHIFT_THRESHOLD

        drift_result = "DRIFT DETECTED" if (volume_spike and sentiment_shift) else "No Drift"
        print(f"  | Cluster: {cid}")
        print(f"  |   Volume Shift: {volume_ratio:.1f}x (prev={prev_size}, cur={cur_size})")
        print(f"  |   Emotion Shift: {max_shift:.0%} (dominant shift: '{shifted_emotion}')")
        print(f"  |   RESULT: {drift_result}")
        print(f"  +{'- ' * 34}")

        if volume_spike and sentiment_shift:
            platform = cid.split("_")[0]
            alerts.append({"cluster_id": cid, "timestamp": now,
                "message": f"[{platform}] {cid}: volume {volume_ratio:.1f}x surge + '{shifted_emotion}' shifted {max_shift:.0%}"})
        elif volume_spike or sentiment_shift:
            factor = "volume spike" if volume_spike else "emotion shift"
            events.append({"cluster_id": cid, "timestamp": now,
                "message": f"{cid}: {factor} detected (single-factor, monitoring)"})

    print(f"  [DRIFT-ANALYZER]  Summary: {len(alerts)} drift alerts, "
          f"{len(events)} single-factor events")
    print("=" * 70)
    print()

    _prev_cluster_sizes = {cid: len(t) for cid, t in cluster_texts.items()}
    _prev_emotion_dist = {
        cid: {e: c / (sum(collections.Counter(emos).values()) or 1)
              for e, c in collections.Counter(emos).items()}
        for cid, emos in cluster_emotions.items()}
    return alerts, events

# ==========================================
# 3. ASYNC INTELLIGENCE (GEMINI)
# ==========================================

def _get_current_model():
    """Return the active model, switching back to Gemini if retry interval has passed."""
    global _active_model, _fallback_since
    with _model_lock:
        if _active_model == GEMMA_MODEL and _fallback_since:
            if time.time() - _fallback_since >= GEMINI_RETRY_INTERVAL:
                _active_model = GEMINI_MODEL
                _fallback_since = None
                print(f" [Model] Retry interval passed — switching back to Gemini")
        return _active_model

def _switch_to_fallback():
    """Switch from Gemini to Gemma after a rate-limit or persistent error."""
    global _active_model, _fallback_since
    with _model_lock:
        if _active_model != GEMMA_MODEL:
            _active_model = GEMMA_MODEL
            _fallback_since = time.time()
            print(f" [Model] Gemini unavailable — switching to Gemma (retry in {GEMINI_RETRY_INTERVAL}s)")

async def get_cluster_label_async(cid_key, texts):
    """Platform-aware labeling: Gemini primary, Gemma fallback, TF-IDF last resort."""
    if not client or len(texts) < 5:
        return "Initial Discussion Forming..."
    platform = "Reddit" if "Reddit" in cid_key else "YouTube"
    source_hint = "subreddit comments" if platform == "Reddit" else "video comment threads"
    prompt = (
        f"CONTEXT: Live {platform} stream ({source_hint}).\n"
        f"DATA SAMPLES: {texts[:20]}\n\n"
        "TASK: Identify the specific news event or core subject.\n"
        "OUTPUT: A professional headline of 5-8 words.\n"
        "RULES: Never use generic words like 'Trending', 'Spike', 'Active', "
        "'Discussion', 'Topic', or 'Monitoring'.\n"
        "Example: 'Federal Reserve Signals March Rate Decision'.\n"
        "Output ONLY the headline.")

    # Extract TF-IDF keywords for logging regardless of model path
    tfidf_keywords = None
    try:
        _vec = TfidfVectorizer(stop_words='english', max_features=4)
        _vec.fit(texts[:50])
        tfidf_keywords = list(_vec.get_feature_names_out())
    except Exception:
        tfidf_keywords = [t[:30] for t in texts[:3]]

    print(f"  [GEMINI-LABELER]  Cluster: {cid_key}")
    print(f"  [GEMINI-LABELER]  Raw keywords sent -> {tfidf_keywords}")
    print(f"  [GEMINI-LABELER]  Using model: {_get_current_model()}")

    model = _get_current_model()
    try:
        response = await client.aio.models.generate_content(
            model=model, contents=prompt,
            config=types.GenerateContentConfig(temperature=0.4))
        title = response.text.strip().replace('"', '')
        words = title.split()
        label = " ".join(words[:8]) if len(words) > 8 else title
        print(f"  [GEMINI-LABELER]  Result: {cid_key} -> \"{label}\"")
        print(f"  +{'- ' * 34}")
        return label
    except Exception as e:
        err_str = str(e).lower()
        is_rate_limit = "429" in err_str or "rate" in err_str or "quota" in err_str or "resource" in err_str
        # If Gemini failed, try Gemma before falling back to TF-IDF
        if model == GEMINI_MODEL:
            _switch_to_fallback()
            try:
                response = await client.aio.models.generate_content(
                    model=GEMMA_MODEL, contents=prompt,
                    config=types.GenerateContentConfig(temperature=0.4))
                title = response.text.strip().replace('"', '')
                words = title.split()
                label = " ".join(words[:8]) if len(words) > 8 else title
                print(f"  [GEMINI-LABELER]  Fallback result: {cid_key} -> \"{label}\"")
                print(f"  +{'- ' * 34}")
                return label
            except Exception:
                pass  # Fall through to TF-IDF
        elif is_rate_limit:
            # Gemma also rate-limited — just log it
            print(f" [Model] Gemma also hit limit: {e}")
        try:
            vectorizer = TfidfVectorizer(stop_words='english', max_features=4)
            vectorizer.fit(texts[:50])
            keywords = " ".join(vectorizer.get_feature_names_out()).title()
            label = f"{platform}: {keywords}"
            print(f"  [GEMINI-LABELER]  TF-IDF fallback: {cid_key} -> \"{label}\"")
            print(f"  +{'- ' * 34}")
            return label
        except Exception:
            label = f"{platform} Cluster {cid_key.split('_')[-1]} Under Analysis"
            print(f"  [GEMINI-LABELER]  Default label: {cid_key} -> \"{label}\"")
            print(f"  +{'- ' * 34}")
            return label

async def run_batch_intelligence(cluster_texts):
    print()
    print("=" * 70)
    print("  [GEMINI-LABELER]  Batch intelligence cycle started")
    print(f"  [GEMINI-LABELER]  Total clusters to evaluate: {len(cluster_texts)}")
    print("=" * 70)
    targets = []
    for platform in ("Reddit", "YouTube"):
        platform_clusters = [(cid, texts) for cid, texts in cluster_texts.items() if cid.startswith(platform)]
        platform_clusters.sort(key=lambda x: len(x[1]), reverse=True)
        targets.extend(platform_clusters[:GEMINI_BATCH_SIZE])
    print(f"  [GEMINI-LABELER]  Top {len(targets)} clusters selected for labeling")
    print("-" * 70)
    tasks = [get_cluster_label_async(cid, texts) for cid, texts in targets]
    results = await asyncio.gather(*tasks)
    print("=" * 70)
    print(f"  [GEMINI-LABELER]  Batch complete: {len(results)} labels generated")
    print("=" * 70)
    print()
    return {str(cid): results[i] for i, (cid, _) in enumerate(targets)}

# 4. TARGET FILE WATCHER & COLLECTORS

def target_watcher():
    """Poll stream_target.txt for keyword changes from the dashboard."""
    while True:
        try:
            if os.path.exists(CONTROL_FILE):
                with open(CONTROL_FILE, 'r') as f:
                    new_targets = json.load(f)
                changed = False
                for key in ("reddit", "youtube"):
                    if new_targets.get(key) and new_targets[key] != target_settings.get(key):
                        changed = True
                        target_settings[key] = new_targets[key]
                if changed:
                    print()
                    print("!" * 70)
                    print(f"  [TARGET-WATCHER]  Keywords updated from dashboard!")
                    print(f"    Reddit  : r/{target_settings['reddit']}")
                    print(f"    YouTube : '{target_settings['youtube']}'")
                    print(f"  [TARGET-WATCHER]  Signaling processor to reset state...")
                    print("!" * 70)
                    print()
                    # Drain the queue so old-keyword data doesn't pollute new results
                    drained = 0
                    while not data_queue.empty():
                        try:
                            data_queue.get_nowait()
                            drained += 1
                        except queue.Empty:
                            break
                    if drained:
                        print(f"  [TARGET-WATCHER]  Drained {drained} stale packets from queue.")
                    _target_changed.set()
        except (json.JSONDecodeError, IOError):
            pass
        time.sleep(3)

def reddit_collector():
    import praw
    try:
        reddit = praw.Reddit(client_id=REDDIT_CLIENT_ID, client_secret=REDDIT_CLIENT_SECRET, user_agent=REDDIT_USER_AGENT)
        last_target = ""
        while True:
            target = target_settings["reddit"]
            if target != last_target:
                last_target = target
                for comment in reddit.subreddit(target).stream.comments(skip_existing=False):
                    if target_settings["reddit"] != last_target: break
                    data_queue.put({"platform": "Reddit", "text": comment.body,
                        "author": str(comment.author), "timestamp": datetime.datetime.now().isoformat()})
    except Exception as e:
        print(f" [Reddit] Collector error: {e}")
        time.sleep(10)

def youtube_collector():
    from googleapiclient.discovery import build
    if not YOUTUBE_API_KEY or "YOUR_" in YOUTUBE_API_KEY: return
    youtube = build('youtube', 'v3', developerKey=YOUTUBE_API_KEY)
    last_target, seed_ids = "", []
    while True:
        target = target_settings["youtube"]
        if target != last_target or not seed_ids:
            try:
                search = youtube.search().list(q=target, part='id', maxResults=5, type='video').execute()
                seed_ids = [i['id']['videoId'] for i in search['items']]
                last_target = target
            except: time.sleep(60); continue
        for vid in seed_ids:
            try:
                res = youtube.commentThreads().list(part='snippet', videoId=vid, maxResults=10).execute()
                for i in res['items']:
                    c = i['snippet']['topLevelComment']['snippet']
                    data_queue.put({"platform": "YouTube", "text": c['textDisplay'],
                        "author": c['authorDisplayName'], "timestamp": datetime.datetime.now().isoformat()})
                time.sleep(2)
            except: break
        time.sleep(120)

# 5. INTELLIGENCE ENGINE

def processor_thread():
    print()
    print("=" * 70)
    print("  SOCIAL PULSE ANALYZER  --  SystemB (Proposed Architecture)")
    print("=" * 70)
    print("  [Engine] Loading NLP & Data Models...")
    print("    -> spaCy (en_core_web_sm)")
    nlp = spacy.load("en_core_web_sm")
    print("    -> SentenceTransformer (all-MiniLM-L6-v2)")
    embedder = SentenceTransformer('all-MiniLM-L6-v2')
    print("    -> Emotion classifier (distilroberta-base, 7-class)")
    emotion_pipe = pipeline("text-classification", model="j-hartmann/emotion-english-distilroberta-base", top_k=1, truncation=True, max_length=512)
    print("    -> DBSTREAM online clusterer")
    clusterer = cluster.DBSTREAM(clustering_threshold=1.0, fading_factor=0.01)
    print("  [Engine] All models loaded successfully.")
    print("=" * 70)
    print()

    cluster_texts = collections.defaultdict(list)
    cluster_entities = collections.defaultdict(collections.Counter)
    cluster_authors = collections.defaultdict(collections.Counter)
    cluster_emotions = collections.defaultdict(list)  # Rolling window: reset each cycle
    last_update = time.time()
    _ingest_count = 0  # Counter for NLP-ENGINE sampling

    if not os.path.exists(DATA_FILE):
        pd.DataFrame(columns=['platform','text','author','emotion','cluster_id','x','y','timestamp']).to_csv(DATA_FILE, index=False)

    print("  [Engine] Ready -- ingesting stream data.")
    print("-" * 70)
    while True:
        # -- Check if dashboard changed the search keyword --
        if _target_changed.is_set():
            _target_changed.clear()
            cluster_texts.clear()
            cluster_entities.clear()
            cluster_authors.clear()
            cluster_emotions.clear()
            clusterer = cluster.DBSTREAM(clustering_threshold=1.0, fading_factor=0.01)
            _ingest_count = 0
            # Wipe stale output files so dashboard doesn't show old labels
            pd.DataFrame(columns=['platform','text','author','emotion','cluster_id','x','y','timestamp']).to_csv(DATA_FILE, index=False)
            for f in (SUMMARIES_FILE, ENTITIES_FILE, AUTHORS_FILE, ALERTS_FILE, EVENTS_FILE):
                atomic_json_write(f, {} if f in (SUMMARIES_FILE, ENTITIES_FILE, AUTHORS_FILE) else [])
            last_update = time.time()
            print("=" * 70)
            print("  [Engine] STATE RESET — all clusters, entities, and emotions cleared.")
            print("  [Engine] Now ingesting fresh data for new keyword.")
            print("=" * 70)

        rows = []
        while not data_queue.empty():
            item = data_queue.get()
            _ingest_count += 1
            text_trunc = item['text'][:512]

            # -- INGESTION-MODULE --
            print(f"  [INGESTION-MODULE]  Packet #{_ingest_count} received  "
                  f"| Source: {item['platform']:>7s}  "
                  f"| Chars: {len(item['text'])}")

            vec = embedder.encode([item['text']])[0]
            emo_result = emotion_pipe(text_trunc)[0][0]
            emo = emo_result['label']
            emo_score = emo_result['score']

            vec_dict = dict(enumerate(vec))
            raw_cid = clusterer.predict_one(vec_dict)
            clusterer.learn_one(vec_dict)  # Train DBSTREAM on each observation
            unique_cid = f"{item['platform']}_{raw_cid}"

            doc = nlp(text_trunc)
            entity_count = 0
            entity_list = []
            for ent in doc.ents:
                if ent.label_ in VALID_ENTITY_TYPES:
                    cluster_entities[unique_cid][ent.text] += 1
                    entity_count += 1
                    entity_list.append(f"{ent.text}:{ent.label_}")

            # ============================================================
            # MODULE 1.1.2  [NLP-ENGINE]
            # ============================================================
            snippet_50 = text_trunc[:50].replace('\n', ' ')
            ent_display = ", ".join(entity_list) if entity_list else "(none)"
            print("+------------------------------------------------------+")
            print("|  [NLP-ENGINE]  Module 1.1.2 — Comment Analysis       |")
            print("+------------------------------------------------------+")
            print(f"  | Raw Text   : \"{snippet_50}...\"")
            print(f"  | Emotion    : {emo:<12s}  | Confidence: {emo_score:.4f}")
            print(f"  | Entities   : {ent_display}")
            print(f"  | Embedding  : SBERT Embedding -> {len(vec)}-dimensional dense vector created.")
            print("+------------------------------------------------------+")

            # ============================================================
            # MODULE 1.1.3  [CLUSTERING-STREAM]
            # ============================================================
            total_active = len(cluster_texts) + (1 if unique_cid not in cluster_texts else 0)
            cluster_weight = len(cluster_texts.get(unique_cid, [])) + 1
            print("+------------------------------------------------------+")
            print("|  [CLUSTERING-STREAM]  Module 1.1.3 — Stream Assign   |")
            print("+------------------------------------------------------+")
            print(f"  | Assignment : Vector assigned to Cluster [{unique_cid}]"
                  f" | Current Weight: {cluster_weight}")
            print(f"  | Global     : Total active micro-clusters: {total_active}")
            print(f"  | Latency    : Status: 0-window assignment complete.")
            print("+------------------------------------------------------+")
            print()

            cluster_authors[unique_cid][item['author']] += 1
            cluster_emotions[unique_cid].append(emo)
            cluster_texts[unique_cid].append(item['text'])

            x, y = float(vec[0] * 10), float(vec[1] * 10)
            rows.append({'platform': item['platform'], 'text': item['text'],
                         'author': item['author'], 'emotion': emo,
                         'cluster_id': unique_cid, 'x': x, 'y': y,
                         'timestamp': item['timestamp']})

        if rows:
            pd.DataFrame(rows).to_csv(DATA_FILE, mode='a', header=False, index=False)

        if time.time() - last_update > UPDATE_INTERVAL_SECONDS:
            print()
            print("*" * 70)
            print("  [Engine] INTELLIGENCE CYCLE TRIGGERED")
            print(f"  [Engine] Clusters tracked: {len(cluster_texts)}  "
                  f"| Total comments ingested: {_ingest_count}")
            print("*" * 70)
            prune_live_data()
            try:
                loop = asyncio.new_event_loop()
                summaries = loop.run_until_complete(run_batch_intelligence(cluster_texts))
                loop.close()
                alerts, events = check_for_drift(cluster_texts, cluster_emotions)
                # Reset rolling window so next cycle compares fresh data only
                cluster_emotions.clear()
                atomic_json_write(SUMMARIES_FILE, summaries)
                atomic_json_write(ENTITIES_FILE, dict(cluster_entities))
                atomic_json_write(AUTHORS_FILE, dict(cluster_authors))
                atomic_json_write(ALERTS_FILE, alerts)
                atomic_json_write(EVENTS_FILE, events)
                print("*" * 70)
                print(f"  [Engine] CYCLE COMPLETE  "
                      f"| Alerts: {len(alerts)}  | Events: {len(events)}")
                print("*" * 70)
                print()
            except Exception as e:
                print(f"  [Engine] Cycle error: {e}")
            last_update = time.time()
        time.sleep(0.1)

if __name__ == "__main__":
    if os.name == 'nt':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    threading.Thread(target=target_watcher, daemon=True).start()
    threading.Thread(target=reddit_collector, daemon=True).start()
    threading.Thread(target=youtube_collector, daemon=True).start()
    processor_thread()

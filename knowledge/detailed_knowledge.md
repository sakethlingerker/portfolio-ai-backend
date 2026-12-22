
# IIIT Hyderabad Speech Lab (LTRC) Research Details

## Research Problem & Architecture Context

From 01 December 2024 to 31 May 2025 (6 months), Saketh Lingerker served as a Research Intern at the Speech Lab, Language Technologies Research Center (LTRC), IIIT Hyderabad under Prof. Chiranjeevi Yarra. The overarching team research problem was "Multimodal Multi-Video Question and Answering", spanning Voice Activity Detection (VAD), Automatic Speech Recognition (ASR), Question Answering, and Video Stitching. Saketh's documented experimental contributions focused on upstream Python speech segmentation: benchmarking rVAD 2.0 frame labels, developing short-gap recovery post-processing, auditing WhisperX forced word alignments, and analyzing SRT subtitle-gap non-speech behavior.

## Experiment 1: Frame-Level rVAD Evaluation & Short-Gap Recovery

Saketh extracted audio from a Udemy lecture video and ran rVAD 2.0 at a 10 ms frame shift across 61,677 total frames (~10.28 minutes), benchmarking binary speech/non-speech predictions against SRT subtitle intervals. Raw rVAD 2.0 achieved a 91.54% baseline frame accuracy, frequently dropping short unvoiced stops and brief intra-utterance pauses.

Saketh implemented a sliding post-processing algorithm converting contiguous runs of 0-frames into 1-frames only when run length was at or below max_gap (50, 80, or 100 frames = 0.5 s, 0.8 s, 1.0 s) and bounded by 1-frames on both sides:

- Baseline rVAD (0 frames): 91.54% accuracy.
- 50 frames (0.5 s): 95.67% accuracy, 0.9733 precision, 0.9807 recall, 0.9770 F1 (TP: 56,635, FP: 1,554, FN: 1,116, TN: 2,372).
- 80 frames (0.8 s): 96.01% accuracy, 0.9670 precision, 0.9912 recall, 0.9790 F1 (TP: 57,244, FP: 1,952, FN: 507, TN: 1,974).
- 100 frames (1.0 s): 96.02% accuracy, 0.9643 precision, 0.9943 recall, 0.9791 F1 (TP: 57,421, FP: 2,123, FN: 330, TN: 1,803).

Comparing the 50-frame and 100-frame configurations, False Negatives dropped by 70.4% (from 1,116 down to 330 frames) while False Positives rose modestly from 1,554 to 2,123. Because accuracy nearly plateaued between 80 frames (96.01%) and 100 frames (96.02%), Saketh identified 0.8 s to 1.0 s as the empirical saturation knee.

## Experiment 2: WhisperX Forced Word Alignment Audit

Mapping WhisperX forced-aligned word intervals onto 10 ms rVAD frames against a 1,877-word SRT transcript showed identical 0.978 word-level VAD coverage and ~0.718–0.719 non-word scores for both WhisperX base (1,877 words, exact count match) and WhisperX large-v3 (1,884 words, with 76 missing words relative to SRT comparison). This demonstrated consistent rVAD speech capture across ASR sizes while proving the need for lexical count cross-checks even on larger models.

## Experiment 3: Subtitle-Gap Non-Speech Analysis & Scientific Caveats

Saketh analyzed intervals between consecutive SRT subtitle blocks (plus 00:00:00,000 to subtitle 1) to audit false-positive speech detections, and also recorded an 80 / 274 (0.2920) subtitle-block boundary check. Crucially, Saketh documented that human-authored SRT subtitles group captions for reading cadence rather than forced acoustic boundaries—meaning inter-subtitle gaps may still contain breathing, hesitation pauses, or trailing speech and should not be treated as ground-truth acoustic silence.

---

# Project Technical Architectures & Engineering Decisions

## Enterprise-Ready RAG Agent — Architecture & Decisions

The Enterprise-Ready RAG Agent follows a 6-stage pipeline built solo in Python:

1. Document Ingestion & Parsing: PyMuPDF (`fitz`) extracts text blocks and appends Markdown tables (`page.find_tables()`) while attaching page-number and section metadata.
2. Parent-Child Recursive Chunking: Custom Python `recursive_split` splits documents into large parent chunks (1200 chars, 200 overlap) and small child chunks (300 chars, 50 overlap).
3. FAISS Vector Indexing: Child chunks are encoded with Sentence-Transformers (`all-MiniLM-L6-v2`) and indexed in an in-memory FAISS `IndexFlatL2` store (no ChromaDB).
4. Similarity Retrieval & Keyword Boost: FAISS retrieves candidate chunks, regex prioritizes explicit `Table X` / `Figure X` queries, and an intent check supports arXiv paper search and PDF download.
5. LLM Synthesis: Calls Groq API chat completions (`llama-3.1-8b-instant` / Llama 3.3 70B) with capped context (12,000 chars) and recent chat history (no Google Gemini fallback in-repo).
6. Source Snippet Rendering UI: Streamlit renders answers alongside expandable page-level retrieved source snippets across multi-turn chat history.
   Key engineering lesson: Complex PDF tables degraded retrieval under naive text splitting, showing that table-to-Markdown restoration, parent-child chunking, and page metadata impact RAG grounding more than prompt phrasing alone.

## Vehicle Insurance MLOps Pipeline — Architecture & Decisions

The Vehicle Insurance MLOps Pipeline automates 6 stages:

1. Cloud Data Ingestion from MongoDB Atlas via Python connectors.
2. Schema-Driven Validation against config/schema.yaml to stop malformed records before training.
3. Feature Transformation using Scikit-Learn, Pandas, and NumPy.
4. Model Training & S3 Benchmark Promotion: Candidate classification models are evaluated against production benchmark metrics stored in AWS S3 and promoted only if they beat the incumbent benchmark.
5. Docker Containerization packaging the model and prediction service into AWS ECR.
6. Automated CI/CD Deployment via GitHub Actions authenticated with AWS IAM onto an AWS EC2 self-hosted runner.
   Key challenges solved: Resolving AWS ECR IAM permissions inside GitHub Actions and EC2 container port-binding constraints. Note that while Jupyter Notebooks represent ~77.5% of repository file volume from exploratory analysis, the production execution runs through modular Python scripts, Docker, and GitHub Actions.

## Smart Feedback Collection & Analysis System — Architecture & Decisions

Built with Python and Flask (SQLAlchemy with SQLite), the system implements role-based access control (`Guest`, `User`, `Admin`) using PyJWT tokens (`auth_middleware.py`) and Werkzeug password hashing (`requirements.txt`). Submitted feedback passes sequentially through `sentiment_analysis.py` (`FixedSentimentAnalyzer`: NLTK VADER primary, falling back sequentially to TextBlob and Custom Rules keyword fallback—not parallel execution), alongside emotion detection (Joy, Trust, Fear, Surprise, Sadness, Anger) and topic extraction. Analytics are rendered on a 30-second auto-refresh dashboard using Chart.js (8 interactive chart types), WordCloud visuals, HTML5, CSS3, and JavaScript, with CSV, PDF, and JSON report exports.

## ATS Resume Expert Pro — Architecture & Decisions

Built in Python and Streamlit (`Resume-Tracking/app.py`), ATS Resume Expert Pro uses PyMuPDF (`fitz`) JPEG rendering and Google Gemini multimodal evaluation:

- **Stage 01 — Cached PyMuPDF JPEG Rendering:** `input_pdf_setup` (decorated with `@st.cache_data`) opens uploaded PDFs with `PyMuPDF` (`fitz`) and renders up to 3 pages as JPEG images (`page.get_pixmap()`).
- **Downstream Stages — Gemini Flash Multimodal Evaluation:** Forwards `pdf_content[0]` (page 1 JPEG), the pasted job description, and mode prompt to Google Gemini (`models/gemini-flash-latest` via `google-generativeai`, cached with `@st.cache_data` and 3-attempt retry handling) to generate ATS match commentary.

## AI Virtual Interior Designer — Architecture & Decisions

Built with PyTorch, Stable Diffusion, CUDA GPU acceleration (with automatic CPU fallback), and Streamlit, the application collects user choices across 6 room types, 5 architectural styles (Modern, Classic, Scandinavian, Tropical, Colonial), wood finishes, and flooring to construct structured diffusion prompts, generating room visuals in 15–30 seconds alongside estimated material costs and shopping links.

## Crop Recommendation System, Flight Fare, ClearView, Polyglot AI & Cloudcast

- Crop Recommendation System (Minor-Project, README titled "Crop Yield Prediction Model"): The documented TensorFlow/Keras neural network performs 22-class crop classification/recommendation (trained on `Crop_recommendation.csv` rather than numerical yield tonnage regression) from 7 soil and climate inputs (N, P, K, temperature, humidity, soil pH, rainfall) and a Flask `/predict` endpoint. In `AI-Powered Forecasting.ipynb`, `StandardScaler` was fit in a preprocessing cell, while the exported `model.pkl` trained and evaluated on unscaled features (0.9485 notebook test accuracy).
- Real-Time Flight Fare Prediction: Applies `LabelEncoder` and `MinMaxScaler` across 300,153 flight booking records and benchmarks 10 Scikit-Learn regressors in `performance1.csv`, saving the top-performing `ExtraTreesRegressor` (R² = 0.9696, Adj. R² = 0.9696, MAE = 1,839.13) to `flight_model.pkl` for Flask inference.
- ClearView – Interactive Air Quality Insights (`github.com/sakethlingerker/ClearView-Interactive-Air-Quality-Insights`, live demo `https://air-quality-insight.streamlit.app/`): Cleans and normalizes multi-station pollutant telemetry (10+ pollutants across 100+ Indian cities) using Python, Pandas, NumPy, and Geopandas into Power BI dashboards and a Streamlit + Plotly + Matplotlib explorer.
  - **Stage 06 — Public Interactive Exploration Web UI:** Provides the public Streamlit + Plotly + Matplotlib explorer hosted on Streamlit Sharing (`https://air-quality-insight.streamlit.app/`) tracking 10+ pollutants across 100+ Indian cities. Granular Stage 06 export (CSV/PNG), caching, and response-latency specifications are undocumented in verified backend records.
- Polyglot AI (`github.com/sakethlingerker/Polyglot-AI-Language-Detection-System`): Trains a Scikit-Learn `SGDClassifier` + `CountVectorizer` on `Language_Detection.csv` (0.8699 notebook test accuracy after dropping 7 languages) alongside `deep-translator` (`GoogleTranslator`) in Flask (`/detect`) and Streamlit across 10 retained languages (English, Portuguese, French, Spanish, German, Danish, Italian, Turkish, Arabic, Russian).
- Cloudcast Weather App: Pure Vanilla ES6+ JavaScript, HTML5, and CSS3 weather app on GitHub Pages using async fetch() against the OpenWeather API with error handling and dynamic glassmorphic CSS custom properties.

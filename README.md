# Automated Photobook Generation Service

A FastAPI-based microservice that builds polished photobook spreads from remote image URLs. The pipeline filters low-quality shots, clusters related memories, lays them out into treemap collages, and optionally generates AI-assisted covers before publishing everything through ImgBB.

## Directory Layout
```
.
├─ Photobook_service.py        # FastAPI app and orchestration logic
├─ Image_filter.py             # Blur detection and near-duplicate removal
├─ new_image_clustering.py     # Sentence-transformer powered clustering (fallback to visual features)
├─ TreeMap_collage_creation.py # Treemap layout engine plus saliency-aware cropping
├─ saliency_image_crop.py      # OpenCV saliency helper used by the collage generator
├─ images/                     # Sample assets for manual testing
├─ startup.sh                  # Container entrypoint (runs optional smoke test, then uvicorn)
├─ Dockerfile                  # Production container definition
├─ requirements.txt            # Python dependencies
├─ EagleHorizonP.ttf           # Title font for description pages
├─ RusticRoadway.otf           # Body font for description pages
├─ .env                        # Local development secrets (never commit real keys)
└─ README.md                   # Project documentation (this file)
```

## Architecture

### Service Orchestration (`Photobook_service.py`)
- Defines the FastAPI application and lazily instantiates a single `PhotobookService` via `get_photobook_service()` so the heavy models load only when first used.
- Centralises environment configuration: ImgBB credentials, Gemini model selection, Pollinations endpoint, and default cover fallbacks.
- Maintains an in-memory `image_cache` keyed by URL so each original download happens once per photobook request. Cached `PIL.Image` objects are reused across filtering, clustering, and collage generation and are cleared at the end of every `/process-photobook` call.
- Generates high-resolution, typography-aware description pages (`create_description_page`) using the bundled Eagle Horizon and Rustic Roadway fonts with a vintage gradient background, then downscales for crisp output.
- Interfaces with ImgBB through `upload_to_imgbb`, translating numpy arrays into JPEG buffers for hosting and returning canonical URLs for the response payload.
- Integrates Gemini + Pollinations for optional cover generation: Gemini refines prompts from all day descriptions; Pollinations renders the art which is then re-hosted on ImgBB for consistent delivery.
- Compresses the full-day workflow inside `process_day`, capturing statistics for filtering, clustering, and collage creation that surface in the API response for observability.
- Adds usability extras such as inserting a blank page (uploaded once per request) when the total number of generated pages is odd, ensuring spreads remain paired.

### Media Processing Services
- **Filtering (`Image_filter.ImageFilterService`)**
  - Detects blur through Laplacian variance and quantifies similarity with perceptual hashes + DBSCAN grouping. The `filter_images` method removes the blurriest frames and near-duplicates, optionally preserving the sharpest shot in each group when `keep_best_quality=True`.
  - Provides quality analytics (`analyze_image_quality`) and convenience helpers for quick filtering. All downloads happen via HTTP requests with configurable timeouts to suit headless deployments.
- **Clustering (`new_image_clustering.ImageClusteringService`)**
  - Prefers the lighter-weight Sentence-Transformer models for image embeddings and automatically picks the best device (`cuda` when available). When transformers cannot load, it falls back to handcrafted visual features (colour histograms + texture metrics) so clustering is resilient.
  - Offers batch embedding from already-cached images, evaluates KMeans cluster counts via elbow or silhouette heuristics, and exposes DBSCAN for density-based grouping when images are sparse.
  - Returns ordered dictionaries of cluster labels to preserve deterministic collage sequencing.
- **Collage Assembly (`TreeMap_collage_creation.TreemapCollageGenerator`)**
  - Uses a recursive slice-and-dice treemap algorithm to tile the 1200×1600 canvas without gaps, applying spacing/border options and multiple size strategies (`balanced`, `hierarchy`, `equal`).
  - Accepts pre-downloaded images to avoid redundant HTTP calls and can synthesise single-image “collages” when a cluster only holds one shot.
  - Optionally routes image downloads through `SaliencyCropper` to emphasise the most salient regions before placement. Saliency cropping uses OpenCV's spectral residual or fine-grained detectors plus configurable padding and minimum area thresholds.

### External Integrations
- **ImgBB**: Required for returning publicly shareable URLs for description pages, collages, blank fillers, and AI-generated covers. Network timeouts are generous (120 s) to cope with large uploads from numpy arrays.
- **Google Gemini**: Optional. When an API key is present, prompts are auto-generated from day descriptions to guide Pollinations with richer context.
- **Pollinations**: Produces the artistic cover artwork. Final renders are normalised to the canvas size and re-hosted on ImgBB.

## End-to-End Workflow

```
POST /process-photobook
     ↓
Load/validate request payload (days → descriptions + URLs)
     ↓
Generate front/back cover prompts (Gemini) → render via Pollinations → upload to ImgBB (fallback to defaults)
     ↓
For each day (ordered as sent):
    Create description page → upload
    Download & cache all images once
    Optional filtering (blur + similarity) → collect statistics
    Cluster kept images (KMeans/DBSCAN heuristics)
    For each cluster:
        Build treemap collage (or single image page)
        Upload collage to ImgBB
    Aggregate description + collages per day
     ↓
If total generated pages is odd → add blank ImgBB page to the last day
     ↓
Assemble ordered response JSON with cover URLs, per-day page lists, and per-step metrics
     ↓
Return `PhotobookResponse`
```

All long-running operations (downloads, uploads, AI calls) are executed sequentially per request to reduce peak memory usage and simplify error handling. Each stage logs progress with contextual details so container logs double as a processing trace.

## API Reference

| Method | Path | Purpose |
|--------|------|---------|
| `GET`  | `/` | Lightweight readiness probe returning service metadata and timestamp |
| `GET`  | `/health` | Basic health report without initialising heavy dependencies |
| `GET`  | `/health/deep` | Forces service instantiation to verify the filter, clustering, and collage subsystems |
| `POST` | `/process-photobook` | Primary pipeline entry point accepting multiple days; returns cover URLs, paginated day output, and processing stats |
| `POST` | `/process-day` | Utility endpoint for testing an individual day payload in isolation |
| `GET`  | `/config` | Fetches runtime toggles for blur detection, similarity removal, and saliency cropping |
| `POST` | `/config` | Updates those toggles and reinitialises the collage generator when needed |

### Request Example (`POST /process-photobook`)
```json
{
  "days": {
    "day1": {
      "description": "A beautiful day at the beach with family",
      "image_urls": [
        "https://example.com/image1.jpg",
        "https://example.com/image2.jpg"
      ]
    }
  }
}
```

### Response Skeleton
```json
{
  "status": "success",
  "message": "Successfully processed 1 days with covers",
  "results": {
    "Front Cover": "https://i.ibb.co/...",
    "days": [
      {
        "name": "day1",
        "page_urls": [
          "https://i.ibb.co/.../day1-description.jpg",
          "https://i.ibb.co/.../day1-cluster-0-collage.jpg"
        ]
      }
    ],
    "Back_cover": "https://i.ibb.co/..."
  },
  "processing_stats": {
    "day1": {
      "filtering": {
        "original_count": 12,
        "filtered_count": 9
      },
      "clustering": {
        "num_clusters": 3,
        "cluster_sizes": {"cluster_0": 4, "cluster_1": 3, "cluster_2": 2}
      },
      "collages_created": 3
    }
  }
}
```

Error responses always follow `{"status": "error", "message": "…"}` with HTTP `4xx/5xx` depending on the failure.

## Configuration

| Variable | Required | Description |
|----------|----------|-------------|
| `IMGBB_API_KEY` | ✅ | Needed to upload generated pages; without it the pipeline cannot return shareable URLs |
| `GEMINI_API_KEY` | ◻️ | Enables richer Pollinations prompts; when absent, default prompts and stock covers are used |
| `GEMINI_MODEL` | ◻️ | Overrides the Gemini model (default `gemini-1.5-flash`) |
| `PORT` | ◻️ | Uvicorn listen port (default `8080`) |

Runtime toggles exposed via `/config`:
- `enable_blur_detection`
- `enable_similarity_removal`
- `enable_saliency_crop`

These flags are persisted in-memory; updating saliency cropping immediately rebuilds the collage generator with the new setting.

Create a local `.env` (excluded from version control) with the variables above, then load it via `python-dotenv` or export them in your shell before starting the service.

## Running Locally

1. **Set up a virtual environment (recommended)**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Windows: .venv\Scripts\activate
   ```
2. **Install dependencies**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
3. **Provide environment variables** via `.env` or shell exports.
4. **Start the API**
   ```bash
   python Photobook_service.py
   ```
   The app listens on `http://localhost:8080` by default.

### Docker

A production-ready image is defined in `Dockerfile`:
```bash
docker build -t photobook-service .
docker run --rm -p 8080:8080 --env-file .env photobook-service
```
`startup.sh` is the container entrypoint; it prints diagnostic information, attempts to run `test_startup.py` (see Known Gaps below), and launches uvicorn with an extended keep-alive timeout for long uploads.

## Logging & Monitoring

- Python's standard logging is configured at `INFO`. Each major stage (downloads, filtering decisions, clustering stats, collage uploads, cover generation) is logged with structured messages to simplify traceability in container logs.
- Failed external calls log stack traces and fall back gracefully (e.g., stock covers, skipping unresponsive images) so pipelines continue wherever possible.


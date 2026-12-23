# MTU3D Teammate Guide

**Purpose:** explain the local web console, the research code, what currently works, and how to run each part.

**Updated:** 24 December 2026

## 1. Project at a glance

MTU3D is a research project about embodied 3D scene understanding: an agent grounds a category, description, or image in a scene and explores to gather more observations. This checkout contains two related but distinct things:

1. A Node.js/browser console for inspecting the project and trying interactive demonstrations.
2. Python research code for 3D perception, vision-language training, navigation, and open-world 3D reinforcement learning.

**Important:** the browser console is not a web wrapper around the released MTU3D checkpoints. Its room scanner and navigation simulator have browser-side demonstration implementations. The Python training/evaluation pipeline is separate and needs the research dependencies, data, and model weights.

## 2. Run the local web console

### Requirements

- Node.js (the project server uses Node's built-in modules; there is no `npm install` step).
- A modern browser with Canvas and file-upload support.
- Internet access only for the optional browser neural engines and their model downloads.

### Start it on Windows

Open PowerShell in the repository root (the folder containing `server.js`) and run:

```powershell
node server.js
```

Open [http://localhost:3000](http://localhost:3000). The server uses port `3000` by default. To choose another port:

```powershell
$env:PORT = "3001"
node server.js
```

Stop the server with `Ctrl+C`. The console has no package manager install or compile step.

## 3. Repository map

- `index.html` — single-page console: Room Scanner, Simulator, OW3D lab, benchmark/paper information, and runtime inspector.
- `web/styles.css` — responsive layout and component styling.
- `web/app.js` — browser simulator, navigation, ray-cast views, occupancy grid, and project information rendering.
- `web/finder.js` — image/video scanner, local CV routines, optional neural-engine loaders, result tables/exports, and taxonomy UI.
- `web/ow3d_rl.js` — interactive point-cloud/next-best-view lab and browser-side learning demonstration.
- `web/taxonomy.json` — base object vocabulary used by the scanner.
- `server.js` — built-in Node HTTP server, static-file serving, health/status/paper APIs, taxonomy and scan-history APIs, and persisted OW3D prototype-memory APIs.
- `api/[...path].js` — Vercel serverless entry point that reuses the same request handler.
- `data/state/` — local JSON state (memory, custom vocabulary, scan history, and evaluation report). Back up this directory before manually changing or deleting state.
- `model/`, `modules/`, `data/`, `optim/`, `trainer/`, `evaluator/`, `configs/`, `hm3d-online/` — Python research implementation and configuration.
- `run.py`, `launch.py`, `run_nav.sh` — research training/launch/evaluation entry points.
- `README.md` — original project setup, dataset/checkpoint preparation, and training/evaluation instructions.
- `vle_collection/README.md` — separate data-collection setup. Check its Habitat version separately from the main setup.

## 4. What the browser console does

### Dashboard and project information

The page provides project/benchmark information, the three-stage pipeline overview, paper citation, and a runtime inspector. The inspector reads `/api/status`; it distinguishes the local interactive console from a ready research inference environment.

### Room Scanner (`Room Scanner`)

1. Choose **Demo Room Image** or **Demo Room Video**, or upload an image/video.
2. Pick a mode: automatic object detection, reference-image matching, or text/color matching.
3. Use **Local CV Only (Offline)** when you want to avoid downloading browser models. Demo media is generated in the browser and is scanned locally.
4. Review the annotated frame, detections, positions, confidence values, and (for video) sampled frames.
5. Export the annotated frame as PNG or the inventory as CSV/JSON. The taxonomy panel can search/add custom labels.

The optional COCO-SSD and MobileNet engines use TensorFlow.js and models loaded from a CDN. OWL-ViT uses Transformers.js and downloads its model when selected. Those options need network access and browser memory; they are not MTU3D checkpoint inference. Upload processing is client-side; the server stores scan-summary metadata in history, not the uploaded media.

### Navigation Simulator (`3D Simulator`)

Select one of the built-in apartment, loft, or studio maps. Pick a category, language, image, or question-answering task; choose the MTU3D-style information-gain/distance policy or nearest-frontier policy; then use **Start**, **Step +1**, **360° Scan**, or **Reset**. The canvases show a first-person view and a 2D occupancy/frontier map; the map can also be clicked to set a waypoint.

This is a deterministic browser simulation using preset maps, Canvas rendering, a ray-cast view, and A* navigation. It does not launch Habitat-Sim and does not run the released navigation checkpoints.

### Open-World 3D RL Lab

The panel provides selectable procedural object examples, a point-cloud viewer, six next-best-view actions, a novelty threshold, and a category-learning control. The local web API updates and persists an 8-D prototype memory bank and its history in `data/state/`.

Treat this as an interactive research visualization/prototype. Its JavaScript demo is not the same execution path as the PyTorch PPO trainer, and the web **Learn** action does not train or load a checkpoint.

## 5. Server API and persisted data

- `GET /api/health` — basic server health.
- `GET /api/status` — local services and optional Python/CUDA/Habitat/checkpoint checks. Add `?refresh=1` to refresh cached checks.
- `GET /api/paper` — paper metadata, abstract, benchmark descriptions, stages, and citation.
- `GET /api/taxonomy` — base vocabulary merged with saved custom items.
- `POST` / `DELETE /api/taxonomy/custom` — add an item or remove one/all custom items.
- `GET` / `POST` / `DELETE /api/search-log` — list, add, or clear scan summaries.
- `GET` / `DELETE /api/ow3d/memory` — read or reset the prototype bank.
- `POST /api/ow3d/learn` — add/refine a prototype from an 8-value descriptor.
- `POST /api/ow3d/episode` — save an OW3D episode summary.
- `GET /api/ow3d/metrics` — read the local evaluation report.
- `GET /api/ow3d/foundation` and `/api/ow3d/checklist` — list adapters and implementation/runtime status.

Locally, the server stores JSON state under `data/state/`. On Vercel, it reads/writes `search-history`, `custom-taxonomy`, and `ow3d-memory` in Upstash Redis; serverless filesystem writes are not persistent. Do not commit personal/test history or downloaded data from `data/state/`.

## 6. Deploy the console to Vercel

1. In Vercel, import the GitHub repository `shouryakumar246001/MTU3D-web`.
2. Set the project root to the repository root and choose the **Other** framework preset. Leave the build command and output directory empty; the console is static HTML/CSS/JavaScript and the Node API is in `api/[...path].js`.
3. Connect an Upstash Redis database through the Vercel Marketplace/integration. Confirm the Vercel project has the server-side environment variables `UPSTASH_REDIS_REST_URL` and `UPSTASH_REDIS_REST_TOKEN`, then redeploy.
4. Visit `/api/health`, `/api/status`, and `/api/taxonomy` on the resulting deployment. `/api/status` reports whether persistent storage is configured.

Without Upstash, read-only API views use default state, but state-changing requests return HTTP 503 and are not saved. With Upstash, the three mutable state collections persist across serverless invocations; concurrent updates are simple read-modify-write operations, so this is intended for a low-volume demo rather than high-write workloads. Keep the Upstash credentials in Vercel environment settings, never in browser code or committed files.

The public API has no built-in authentication: visitors can change shared taxonomy/memory and clear or add history. Enable Vercel Deployment Protection or implement authentication before sharing a writable deployment. Vercel runs the web console only; it does not provide the Python/CUDA/Habitat runtime, model checkpoints, or benchmark datasets required for MTU3D inference.

## 7. Python research pipeline

The main README describes three stages:

1. **Stage 1 — 3D perception/instance segmentation:** `model/embodied_pq3d_instseg.py` and `configs/embodied-pq3d-final/embodied_scan_instseg.yaml`.
2. **Stage 2 — vision-language-exploration training:** `model/query3d_vle.py` and `configs/embodied-pq3d-final/embodied_vle.yaml`.
3. **Stage 3 — online navigation/evaluation:** scripts under `hm3d-online/` with `run_nav.sh`.

The repository also contains `model/open_world_rl_agent.py`, `trainer/train_ow3d_rl.py`, and `evaluator/eval_ow3d_rl.py` for the separate OW3D-RL experiment. The evaluator is a CPU NumPy/scikit-learn path; the full PyTorch trainer is a separate, heavier path.

For the main MTU3D setup, the root README specifies Python 3.8, PyTorch 2.0.0, torchvision 0.15.1, MinkowskiEngine, FastSAM, and HabitatSim/HabitatLab, plus downloaded datasets and checkpoints. Follow the README for exact commands and paths. The `vle_collection` subproject has its own environment instructions; do not assume its Habitat version is identical to the main setup.

## 8. Current readiness and result interpretation

- The Node/browser console runs independently of the Python training environment.
- In the checked local environment, `/api/status` reports `interactive-simulator`, not `neural-ready`.
- No trained MTU3D checkpoint files or full benchmark datasets are included in this checkout. The root README links to the official checkpoint/data downloads and explains the configuration paths.
- Browser Local CV and the generated demo scenes can be tried without those MTU3D weights.
- The displayed paper benchmark gains are results reported by the paper; they are not a fresh run of the current checkout.
- `data/state/ow3d_eval_report.json` is a separate CPU report on generated/procedural partial point clouds. It is not a result on the official MTU3D benchmarks and should not be presented as one.
- This checkout was smoke-tested locally: health/status and static/API routes returned successfully; the demo image and 12-frame demo video scanner ran; simulator navigation completed without browser errors.

## 9. Troubleshooting

- **Port already in use:** set `PORT` to a free port in the same PowerShell window, then restart `node server.js`.
- **Blank/old page:** use the Node server URL (`http://localhost:3000`) and reload; a static-only server will not provide the console APIs.
- **Scanner neural model stays loading:** check network/CDN access, or select **Local CV Only (Offline)**.
- **No real MTU3D inference:** install the documented research runtime, download required checkpoints and datasets, and update the paths in the configs/navigation scripts. A browser page by itself cannot replace these steps.
- **Python/CUDA/Habitat check is not ready:** review `/api/status` and use the exact setup section for the relevant subproject. The research stack is separate from the Node console.
- **State looks unexpected:** inspect `data/state/` before clearing it. The API `DELETE` routes intentionally erase scan history or reset learned prototype memory.

## 10. Research reference

The original paper is “Move to Understand a 3D Scene: Bridging Visual Grounding and Exploration for Efficient and Versatile Embodied Navigation” (ICCV 2025). The original author list and research source are retained in the project; the local console's Research Lead card is a separate site label.

Useful links:

- Project page: <https://mtu3d.github.io/>
- Paper: <https://arxiv.org/abs/2507.04047>
- Checkpoints: <https://huggingface.co/bigai/MTU3D>
- Dataset: <https://huggingface.co/datasets/bigai/MTU3D>
- This web-console repository: <https://github.com/shouryakumar246001/MTU3D-web>

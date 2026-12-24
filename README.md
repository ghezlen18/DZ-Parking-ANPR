# DZ Parking ANPR — Algerian Vehicle License Plate Recognition

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Real-time **Algerian Automatic Number Plate Recognition (ANPR / *Reconnaissance de Matricules*)** pipeline for parking entry and exit IP cameras (`RTSP`), featuring **ROI vehicle tracking, perspective deskewing, digit-only OCR, multi-frame temporal voting, and Algerian plate format validation (`01–58` wilayas)**.

> **Step-by-Step Guide:** Read the plain-language implementation handbook in [docs/GUIDE.md](docs/GUIDE.md).

---

## Algerian License Plate Specification

Standard Algerian plates are **digits-only** (no letters), with **white front plates** and **yellow rear plates**, structured as:

```text
[ NNNNNN ] - [ T YY ] - [ WW ]
  serial       type+yr   wilaya (01..58)
```

- **Serial (`NNNNN` or `NNNNNN`):** 5 or 6 digits
- **Vehicle Type (`T`):** `1` passenger car, `2` truck, `3` van, `4` bus, `5` tractor, `6–9` other/special categories
- **Registration Year (`YY`):** 2 digits (e.g., `22` = 2022)
- **Wilaya Code (`WW`):** `01` to `58` (e.g., `16` Algiers, `25` Constantine, `31` Oran)

Restricting OCR strictly to digits `0–9` and validating against this grammar dramatically reduces misreads on noisy CCTV crops.

---

## System Architecture

```text
Parking Gate IP Cameras (RTSP · 8–15 FPS + Gate Lane ROI)
   │
   ▼
1. Vehicle Detection & Tracking       (YOLO11n + ByteTrack inside gate ROI)
   │
   ▼
2. License Plate Localization         (Fine-tuned YOLO11n-Plate / YOLO11n-Pose 4 corners)
   │
   ▼
3. Deskewing & Night Enhancement      (Perspective warp + CLAHE contrast normalization)
   │
   ▼
4. Digit-Only OCR + Multi-Frame Vote  (PaddleOCR / RapidOCR / PARSeq + confidence-weighted vote)
   │
   ▼
5. DZ Validator + Parking Dashboard   (01–58 grammar check, whitelist match, guard alert & barrier log)
```

---

## Repository Structure

```text
DZ-Parking-ANPR/
├── README.md
├── LICENSE
├── .gitignore
├── .env.example
├── requirements.txt
├── .github/workflows/ci.yml
├── configs/
│   └── config.example.yaml          # Gate camera RTSP templates, lane ROI, voting & whitelist settings
├── data/
│   ├── plates_dataset/              # Annotated DZ white/yellow plate crops (gitignored)
│   ├── recordings/                  # Day & night gate test clips (gitignored)
│   └── snapshots/                   # Logged entry/exit plate crops (gitignored)
├── models/                          # YOLO plate detector & ONNX/TensorRT OCR weights (gitignored)
├── src/
│   ├── ingestion/                   # RTSP stream reader with auto-reconnect & lane ROI mask
│   ├── detection/                   # YOLO11 vehicle tracker + plate bounding-box/keypoint detector
│   ├── preprocess/                  # 4-corner deskewing, CLAHE glare cleanup & plate quality filter
│   ├── ocr/                         # Digit-only RapidOCR / PaddleOCR / PARSeq wrapper
│   ├── postprocess/
│   │   └── dz_plate_validator.py    # Algerian plate parser, 01–58 validator & multi-frame voter
│   └── storage/                     # SQLite / PostgreSQL whitelist & entry/exit event logs
├── api/                             # FastAPI backend (live gate feed, guard override, whitelist CRUD)
├── scripts/                         # Offline clip replay, plate dataset fine-tuning & ONNX export
├── evaluation/                      # Track-level full-plate accuracy, CER, day/night & latency eval
├── docs/                            # Gate camera angle/IR guide & Failure Gallery
└── tests/
    └── test_dz_plate_validator.py   # Unit tests for DZ plate grammar & multi-frame voting
```

---

## Model Stack

| Stage | Day-1 Baseline | Production Upgrade |
| --- | --- | --- |
| **Vehicle Tracking** | `YOLO11n` + `ByteTrack` | `YOLO11s` + `ByteTrack` |
| **Plate Detection** | Pretrained `YOLO11n-Plate` | Fine-tuned `YOLO11n-Pose` *(4-corner auto-deskew)* |
| **Plate OCR (`0–9`)** | `RapidOCR` / `PaddleOCR PP-OCRv4` | Fine-tuned `PARSeq` or `LPRNet` *(DZ white/yellow + night)* |
| **Post-Processing** | Multi-frame majority vote + DZ regex | Confidence-weighted per-digit vote + 1-digit fuzzy whitelist |
| **Inference Runtime** | `ONNX Runtime` | `TensorRT (FP16)` |

---

## Step-by-Step Implementation & Testing Roadmap

### Phase 1 — Gate Camera Audit & Real Dataset
- [ ] Audit gate cameras: verify **plate width $\ge 90\text{ px}$**, shutter speed (minimal motion blur), and night IR headlight glare.
- [ ] Capture ~300–500 real Algerian entry/exit vehicle clips (day + night, white front + yellow rear plates) and build a Golden Evaluation Set (~100 labeled vehicle passages).

### Phase 2 — End-to-End Detection, OCR & Multi-Frame Voting
- [ ] Implement auto-reconnecting `RTSP` reader + gate lane ROI filter in `src/ingestion/`.
- [ ] Wire `YOLO11n + ByteTrack` + plate cropper in `src/detection/`.
- [ ] Add perspective deskewing + CLAHE normalization in `src/preprocess/`.
- [ ] Connect `RapidOCR` / `PaddleOCR` (digits only) in `src/ocr/` and feed frame reads into `src/postprocess/dz_plate_validator.py`.

### Phase 3 — Fine-Tuning & Shadow-Mode Validation (1 Week)
- [ ] Fine-tune the plate detector (and OCR if needed) on local white/yellow night crops.
- [ ] Run **1 week in Shadow Mode** alongside the parking security guard log.
- [ ] Target metrics: **Plate Recall `> 98%`**, **Full-Plate Exact Track Accuracy `≥ 95%` day / `≥ 90%` night**, **CER `< 1–2%`**, **End-to-End Latency `< 1.5s`**.

### Phase 4 — Guard Dashboard, Whitelist & 24h Soak Test
- [ ] Build FastAPI backend + live guard monitoring UI (auto-log authorized vehicles, flag low-confidence/dirty/non-standard plates for manual approval).
- [ ] Run a 24-hour continuous multi-camera reliability test checking memory usage and camera drop recovery.

---

## Quickstart & Running Tests

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cp configs/config.example.yaml configs/config.yaml
cp .env.example .env

pytest -q
```

---

## License

This project is licensed under the [MIT License](LICENSE).

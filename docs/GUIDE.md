# Simple Guide — Algerian Parking License Plate Recognition (`DZ-Parking-ANPR`)

A clear, jargon-free handbook for building your **`DZ-Parking-ANPR`** internship project—automatically reading Algerian vehicle plates (*matricules*) when cars enter or exit the company parking gate.

---

## 1. The Big Picture (Do You Need Training?)

Good news: **Parking ANPR is usually easier and even more accurate (95–99%) than walk-through face recognition** because cars slow down at the barrier and plates never change expression!

- **Day-1 Prototype (`0` trainable parameters):**
  Works immediately with **zero training** using pretrained `YOLO11n` (cars) + a pretrained open-source plate detector + `RapidOCR` / `PaddleOCR` (digits `0–9`).
- **Production Upgrade (~80% → ~98% accuracy):**
  Unlike Face *Pointage*, doing **1 light fine-tune** of the tiny **`YOLO11n-Plate`** detector (~2.6M params) on **300–500 real photos from your company's gate** (white front plates + yellow rear plates + night headlights) gives a huge accuracy jump—and takes only **~10–15 minutes on a free Kaggle/Colab GPU**.

---

## 2. Why Algerian Plates Are a Huge Advantage

Standard Algerian plates have **digits ONLY (zero letters!)**, with **white front plates** and **yellow rear plates**:

```text
  123456   -   1 22   -   25
  ──────       ─ ──       ──
  Serial     Type Year  Wilaya (01–58)
 (5 or 6)    (1–9)      (e.g. 25 Constantine, 16 Algiers)
```

Because of this strict national format:
- You force your OCR reader to output **only `0–9`** (no `O` vs `0` or `I` vs `1` confusion!).
- Your validator (`src/postprocess/dz_plate_validator.py`) automatically catches bad reads—like a fake wilaya `99` or vehicle type `0`—before anything hits the database.

---

## 3. What Happens in 3 Seconds When a Car Arrives at the Gate

```mermaid
flowchart TD
  A["1. Gate Camera Feed + Lane Box (ROI)<br/>(8–12 latest frames/sec · ignore street traffic)"] --> B["2. Track the Entering Car<br/>(YOLO11n + ByteTrack -> Car #7)"]
  B --> C["3. Detect & Clean the Plate<br/>(YOLO11n-Plate -> Deskew tilt + CLAHE night cleanup)"]
  C --> D["4. Read Digits Across 10–20 Frames & Vote<br/>(RapidOCR / PaddleOCR -> per-digit majority vote)"]
  D -->|Valid DZ plate & high confidence| E["5. Match Whitelist & Log Entry<br/>(Auto-log / open gate · 60s cooldown)"]
  D -->|Dirty, glare, or invalid format| F["Flag for Security Guard<br/>(Shows live plate crop for 1-click confirm)"]
```

### Step 1 — Watch Only the Gate Lane (`RTSP + ROI`)
- Pull the gate camera stream in a background thread at **8–12 frames per second** (always grabbing the newest frame so there is no lag).
- Draw a simple **Region of Interest (ROI)** polygon over the actual entry lane so your AI ignores cars driving past on the street or already parked in the lot.

### Step 2 — Track the Car (`YOLO11n` + `ByteTrack`)
- `YOLO11n` spots every car inside the gate lane, and `ByteTrack` labels it **`Car #7`** across all ~15–25 frames while it slows down at the barrier.

### Step 3 — Find & Clean Up the Plate (`YOLO11n-Plate` + Deskew/CLAHE)
- Inside `Car #7`'s box, a lightweight plate detector crops tightly around the license plate.
- Skip tiny/blurry plates (under ~85 pixels wide).
- Straighten tilted plates (**deskew**) and apply lightweight contrast enhancement (**CLAHE**) so shadowed or nighttime plates stay readable.

### Step 4 — Read Digits Across Multiple Frames & Vote
- Never trust a single frame! One frame might have headlight glare turning `6` into `8`, while the other 14 frames clearly read `6`.
- Run **`RapidOCR` / `PaddleOCR`** (digits `0–9` only) on each clear crop of `Car #7`, clean common letter-to-digit mistakes (`O→0`, `I→1`, `S→5`, `B→8`), and run **confidence-weighted voting** per digit position (`vote_track_plates()` is already coded in your repo!).

### Step 5 — Validate, Check Whitelist & Log
- Check that the winning number follows the **Algerian plate rules** (10 or 11 digits, type `1–9`, wilaya `01–58`).
- Compare against the company's authorized vehicle list:
  - **Exact match:** Log timestamp + plate snapshot (and optionally send an open signal to the barrier).
  - **1-digit off / dirty / special plate (diplomatic, military, temporary):** Never guess silently—pop up a clean **"Guard Review"** card with the cropped plate photo!
- **Cooldown (60 seconds):** Ignore the same plate for 1 minute so a car waiting at the barrier isn't logged 10 times.

---

## 4. How the 4 Models Work Together & Their Sizes

| Stage | Model | What It Does Simply | Parameters | Needs Training? |
| --- | --- | --- | :---: | :---: |
| **1. Car Spotter** | **`YOLO11n`** | Scans the lane once and puts a box around every car | **~2.6 M** (~6 MB) | No (`0` trainable) |
| **2. Car Memory** | **`ByteTrack`** | Predicts car movement so `Car #7` keeps one ID across frames | **0** *(pure math)* | No |
| **3. Plate Finder** | **`YOLO11n-Plate`** *(or `YOLO11n-Pose` for 4 corners)* | Tiny YOLO trained only to find the rectangle/4 corners of the license plate | **~2.6 M** (~6 MB) | Day 1: No · Best accuracy: ~15-min fine-tune on 300–500 DZ gate photos |
| **4. Digit Reader** | **`RapidOCR` / `PaddleOCR`** *(upgrade: `PARSeq` or `LPRNet`)* | Reads the sequence of digits `0–9` left-to-right from the plate strip | **~3–10 M** (~10–20 MB) | Day 1: No · Optional fine-tune if night glare is severe |

**Total pipeline:** **~8–15 M parameters (~25–40 MB total)** — super lightweight!

### Does It Need a GPU?
- **1–2 gate cameras (or laptop demo):** **No GPU needed!** Runs smoothly on a regular CPU via **ONNX Runtime** because OCR only runs when a car is actually inside the gate ROI.
- **3–6+ gate cameras:** A small **Jetson Orin Nano** or an entry-level **NVIDIA GPU** (RTX 3060/4060) easily runs everything in real time under 1 second.

---

## 5. Gate Camera Setup Tips (Especially for Nighttime!)

> [!TIP]
> Nighttime **headlight glare** is the #1 enemy of parking ANPR—bright headlights turn white reflective plates into glowing white rectangles if the camera isn't tuned.

- **Plate clarity:** The license plate should be at least **90–110 pixels wide** when the car reaches the barrier.
- **Mounting position:** Place the camera **1.5–2.2 m high**, angled slightly downward at the entry lane (keep horizontal/vertical angle under **30°**).
- **Camera settings to ask IT for:**
  - Fast shutter speed (`≤ 1/500 s`) to stop motion blur on rolling cars.
  - Turn on **HLC (Highlight Compensation)** or adjust night IR brightness so reflective plates don't wash out into pure white.
- **Front vs. Rear:** Entry camera sees **white front plates**; exit camera (or rear-facing camera) sees **yellow rear plates**—make sure you test both!

---

## 6. How to Test Safely Before Going Live

1. **Offline Test (Week 1):** Record **~100 real vehicle passages** (sunny midday + rainy/cloudy + night headlights) and replay them offline to check full-plate exact match accuracy.
2. **Shadow Mode (Week 2):** Run live on the gate cameras for **5–7 days** alongside the security guard's paper/manual log without controlling the barrier yet. Compare every single entry at the end of each day.
3. **Target Numbers for Your Internship Report:**
   - **Plate Detection Recall:** `> 98%`
   - **Exact Full-Plate Accuracy (after voting):** `≥ 95%` day / `≥ 90%` night
   - **Speed (car reaches ROI → plate logged):** `< 1.5 seconds`

---

## 7. Simple Database & Troubleshooting

Store 3 clean tables in `SQLite` / `PostgreSQL`:
- `authorized_vehicles` (plate number, owner name, vehicle description, active)
- `gate_events` (plate number, gate camera, entry/exit, confidence, timestamp, snapshot path)
- `guard_alerts` (unreadable / unauthorized / low-confidence reads for 1-click guard confirmation)

| Problem | Why It Happens | Easy Fix |
| --- | --- | --- |
| Plates glow pure white at night | Strong headlights or IR reflection | Ask IT to turn on **HLC** / lower night exposure + test faster shutter |
| Random cars on the street get logged | No lane mask | Tighten `roi_polygon` strictly around the parking barrier lane |
| `0`, `6`, `8` occasionally swapped | Single-frame glare or dirt | Increase `min_frame_votes` (3–5 frames) + enforce Algerian `01–58` validator |
| Tilted plates misread | Camera mounted too far to the side | Enable 4-corner deskewing (`YOLO11n-Pose`) or move camera closer to lane center |
| Two tailgating cars merge | Close bumper-to-bumper entry | Keep `ByteTrack` tracking full cars + trigger plate crop only near barrier line |

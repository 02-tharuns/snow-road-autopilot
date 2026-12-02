# SnowDrive: Self-Driving on Snow-Covered Roads (Simulation)

> A car that drives itself on a snow-covered road in the CARLA simulator, using a fine-tuned AI vision model and the
> lane-estimation method from the paper *SnowyLane: Robust Lane Detection on Snow-covered Rural Roads Using
> Infrastructural Elements* (Gamerdinger et al., 2025).

---

## 1. Results at a Glance

Two cars drive the **same road** (same start point and weather) while the road goes from clear to **fully
snow-covered** (100 %). "Without leaving the lane" is scored strictly: the car must stay in the lane it **started** in,
measured from CARLA's map (not used for driving).

| Route | Conventional lane keeping | **Ours: snow-trained AI + Bézier lanes + lane memory** |
|---|---|---|
| Town04 highway, start A (75 s) | 217 m, then **left the lane** at 37 s | **476 m, never left the lane** |
| Town04 highway, start B (75 s) | 306 m, then **left the lane** at 58 s | **479 m, never left the lane** |
| Town02 town roads incl. a 90° corner (35 s), **a town never seen in training** | 145 m, then **left the lane** at 33 s | **203 m, never left the lane** |
| Town02, another start (seed 3, 35 s), incl. a junction | not run | **186 m, never left the lane** (slows down at the junction) |
| Town07 **rural** winding roads (seed 7, 40 s), **never seen in training** | not run | **188 m, never left the lane** |
| Town07 rural, another start (seed 5, 40 s) | not run | **197 m, never left the lane** |

| | Conventional lane keeping | Ours |
|---|---|---|
| How it finds the lane | Follows painted lane markings | AI finds its own lane, the road and the roadside objects (guardrails, kerbs, poles, trees); Bézier curves (SnowyLane method); remembers its distance to the road edges |
| Heavy snow | Markings vanish → lane lost → drifts out of the lane | Stays in its lane, also through the 90° corner |

**Demo videos:** `snowdrive_demo_town04.mp4` and `snowdrive_demo_town02.mp4` (conventional left, ours right).

**Real winter video** (CADC dataset, Waterloo, Canada): on a **snow-covered city street with no visible lane markings**
(sequence 2019_02_27/0059, 100 frames), the AI found its lane on **100 % of the frames**, although it was trained only
in the simulator. About 20–35 ms per frame, faster than the 10 FPS recording. See [5.8 Real video](#58-real-video-demorun_videopy).

**Fine-tuning effect** (IoU on Town02, a town never used for training, **heavy snow**):

| Detecting... | Clear-trained model | Snow-trained model | Final model (snow + corners + roadside) |
|---|---|---|---|
| Lane markings | 14.5 % | 57.4 % | **60.8 %** (≈ 4×) |
| The car's own lane | 87.3 % | 87.0 % | **87.3 %** |
| Road | 73.4 % | 75.9 % | **76.3 %** |
| Roadside objects (new class) | — | — | **86.7 %** |

---

## 2. The Problem

Self-driving cars stay in their lane by finding the painted lane markings. When a road is covered in snow, the markings
disappear: a normal lane detector loses the lane and the car drifts off the road.

The SnowyLane paper shows two ways to fix this:

1. **Train the AI on snow.** Models that have only seen clear roads fail in snow; adding snowy data makes them robust.
2. **Use the road's structure instead of its paint.** Find something still visible beside the road, fit smooth
   **Bézier curves** through it, and shift those curves inward by a known lane width to recover the lane.

This project implements both ideas in a closed-loop simulation and compares them against a conventional
lane-marking-based car.

## 3. Where the AI Is

| Part | What it does | AI? |
|---|---|---|
| **Vision model** | Marks every pixel of the camera image as background, road, the car's own lane, lane marking, or **roadside object** (guardrail, kerb, pole, sign, tree...) | **Yes.** SegFormer-B0 (transformer), **fine-tuned** from Cityscapes weights on our own snow data |
| **Training data** | 12,239 road images + 2,500 extra corner images | **Generated and labelled automatically** by the simulator (no manual labelling) |
| Lane estimation | Turns the model's output into a lane-centre line; checks the AI against the road edges and remembers where the lane is | Algorithm (paper's Bézier fit + inward shift + lane memory) |
| Driving control | Turns the lane centre into steering and speed | Algorithm (pure pursuit + PID) |

**AI automation:** the whole driving task (seeing, deciding and steering) runs with no human, and the normally manual job of
labelling training data is automated too.

### Workflow at a Glance

The project has **two phases**: the AI is **trained once**, then the car **drives** with it 20 times per simulated
second. CARLA has no snow on roads, so snow is **painted onto the camera image**; the AI only ever sees that painted image.

```
PHASE 1: TRAINING (once, offline)                 PHASE 2: DRIVING (every 50 ms of simulated time)

CARLA autopilot drives 5 towns                    Camera image (CARLA)
        ↓                                                 ↓
Save image + automatic label per frame            Paint snow on it
        ↓                                                 ↓
Fine-tune SegFormer, adding random snow           AI marks own lane / road / markings / roadside
        ↓                                                 ↓
Trained model  ─────────────────────────────►     Top-down map → lane centre (Bézier + road edges + lane memory)
                                                          ↓      (GPS route takes over at junctions)
                                                  Steering + speed → car moves → next frame
```

**Phase 1: training**
1. `run_collect.bat` restarts CARLA for each town and runs `sim/collect_data.py`: a car drives on autopilot and every
   0.25 s saves the clean image, CARLA's per-pixel tags, and an **automatic label** (own lane from the road map, road,
   markings). No manual labelling. Town02 is kept out for testing. `run_collect_bends.bat` adds bend/corner frames.
2. `perception/train.py` fine-tunes SegFormer-B0. `perception/dataset.py` paints **random snow** on every image (so each
   image is seen clear and snowy) and adds the **roadside** class from the tags. Models built in stages:
   `baseline` (clear only, used by the conventional car) → `snow` → `snow_bends` → **`snow_roadside`** (final).

**Phase 2: one frame of driving** (`demo/run_demo.py`)
1. CARLA steps the world; it waits for our code, so a slow AI never makes the driving worse.
2. `sim/snow.py` paints snow (schedule or the live slider).
3. `perception/infer.py` runs the AI → a class for every pixel.
4. `lanes/birdseye.py` turns that into a top-down map in metres.
5. `lanes/estimator.py` finds the lane centre: follows the AI's own lane, fits **Bézier curves** (`lanes/bezier.py`),
   finds the **road edges**, and uses **lane memory** when the AI's lane looks wrong.
6. `sim/route.py` (our car only): through junctions, follow the GPS-style route from the road map.
7. `control/controllers.py`: pure-pursuit steering and PID speed (slower in snow, before bends, in junctions).
8. Scoring (never used for driving) checks the car against its route lane → IN LANE / LEFT THE LANE.
9. The frame is drawn (chase camera, AI view, top-down view, HUD) and written to the video.

**The two cars run the same loop**; only the model (`baseline` vs `snow_roadside`), the lane finding (`--lanes markings`
vs `--lanes ego`) and junction navigation (camera only vs GPS route) differ.

**Not in Git** (on the RTX 5060 laptop only): trained models (`models/`), training data (`C:\Pulsemo\data`), demo videos,
CARLA and the Python environment (`.venv`, rebuilt from `requirements.txt`). What every file in the repository does: see [10. Repository Structure](#10-repository-structure).

**Demo day:** double-click `run_gui.bat` → **Start CARLA** (wait for the green dot) → Car **Both**, Town02 or Town07,
start point 7, live window on → **Run demo** → drag **Snow %** while our car drives and press `o` for the AI view →
results table and side-by-side video appear.

---

## 4. Architecture

The system has three parts: an **offline training pipeline** (run once), the **driving loop** (runs 20 times per
simulated second), and an optional **Alpamayo replay** for comparison.

### 4.1 Overview

```mermaid
flowchart LR
    subgraph OFF["① Training pipeline (offline, once)"]
        direction TB
        COL["Autopilot data collection<br/>6 towns + corner runs"]
        DS[("Dataset<br/>12,239 + 2,500 frames<br/>image · semantic tags · label")]
        TRN["Fine-tune SegFormer-B0<br/>snow added on the fly"]
        MOD[("Trained model<br/>models/snow_roadside")]
        COL --> DS --> TRN --> MOD
    end

    subgraph LOOP["② Driving loop (every 50 ms of simulated time)"]
        direction TB
        CAM["CARLA cameras"] --> SNW["Snow generator"] --> PER["AI perception"]
        PER --> LAN["Lane estimation<br/>Bézier + road edges + lane memory"]
        LAN --> CTL["Controller"] --> VEH["Vehicle"]
        VEH -. "next frame" .-> CAM
    end

    subgraph EVAL["③ Evaluation and output"]
        direction TB
        SCR["Scoring from CARLA map<br/>(not used for driving)"]
        VID["Demo video + HUD"]
        ALP["Alpamayo 2 Edge replay<br/>(WSL, optional)"]
    end

    MOD ==> PER
    VEH --> SCR
    LAN --> VID
    CAM -. "recorded drive" .-> ALP
```

### 4.2 Driving loop in detail

```mermaid
flowchart TD
    subgraph SIM["CARLA 0.9.15 · synchronous mode · 20 FPS"]
        RGB["Front RGB camera<br/>640×360, 1.6 m high, pitched 8° down"]
        SEM["Front semantic camera<br/>pixel tags: road, lane line, sidewalk, terrain..."]
        CH["Chase camera + its semantic camera<br/>(video only)"]
        VEH["Vehicle (Tesla Model 3)<br/>+ collision sensor"]
        MAP["Road map / waypoints"]
    end

    SCHED["Snow schedule<br/>clear → 100 % over 12–25 s"]
    RGB --> SNOW
    SEM --> SNOW
    SCHED --> SNOW
    SNOW["Snow generator · sim/snow.py<br/>road → white with texture and shading<br/>lane lines fade out first<br/>sidewalks/terrain → bright snowbanks<br/>~35 ms per frame"]

    SNOW -->|"snowy RGB image: the ONLY input the AI sees"| SEG

    subgraph PERC["Perception (AI) · perception/infer.py"]
        SEG["SegFormer-B0, fine-tuned<br/>~4 M parameters, GPU"]
        CLS["Class map per pixel<br/>0 background · 1 road · 2 own lane<br/>3 lane marking · 4 roadside object"]
        SEG --> CLS
    end

    CLS --> BEV["Bird's-eye view · lanes/birdseye.py<br/>inverse perspective mapping<br/>3–30 m ahead, ±15 m sideways, 10 cm cells"]

    subgraph EST["Lane estimation · lanes/estimator.py (see 4.3)"]
        MARCH["Lane marching<br/>follow own lane and whole road step by step"]
        BZ["Bézier fit + inward shift<br/>(SnowyLane eq. 1–9) · lanes/bezier.py"]
        EDGE["Road edges<br/>road ↔ roadside objects"]
        MEM["Lane memory<br/>learned distance to left / right edge"]
        DEC{"Trust the AI's<br/>own lane?"}
        MARCH --> BZ --> DEC
        MARCH --> EDGE --> MEM --> DEC
        DEC --> SM["Temporal smoothing<br/>hold up to 1.5 s if lost"]
    end
    BEV --> MARCH

    SM -->|"lane-centre path (x, y) in metres"| PP
    SM --> CS

    subgraph CTRL["Control · control/controllers.py"]
        PP["Pure pursuit steering<br/>look-ahead 6–14 m, smoothed"]
        CS["Curve speed limit<br/>sideways accel ≤ 1 m/s²"]
        TGT["Target speed<br/>35 km/h × (1 − 0.4 × snow)<br/>3 m/s if lane lost"]
        PID["Speed PID<br/>throttle / brake"]
        CS --> TGT --> PID
    end

    PP -->|"steer"| VEH
    PID -->|"throttle / brake"| VEH

    VEH --> SCORE["Scoring · StartLaneTracker<br/>offset from the lane it STARTED in<br/>stop: 4 s out of lane or collision"]
    MAP --> SCORE
    CH --> VIDEO
    SM --> VIDEO
    SCORE --> VIDEO
    VIDEO["Video writer · 1280×720<br/>chase cam · AI view · top-down · HUD"]
```

*The conventional car runs the same loop with the clear-trained model and `--lanes markings`: its lane estimation
follows only painted lane markings (nearest marking each side, shifted half a lane width inward).*

### 4.3 Lane decision (lane memory)

```mermaid
flowchart TD
    IN["Bird's-eye class map"] --> A["March along the AI's own lane<br/>→ left/right boundaries → Bézier → lane centre"]
    IN --> B["March along the whole road<br/>→ left/right road edges, keeping only edge points<br/>that are inside the camera view"]
    B --> W{"Road width?"}
    W -->|"&lt; 5 m: one lane"| E1["Edge estimate = road middle"]
    W -->|"5–9 m: two-way road"| E2["Edge estimate = right edge − ¼ width"]
    W -->|"&gt; 9 m: multi-lane"| E3["No edge estimate<br/>(edges can't tell which lane)"]

    A --> C1{"Own lane covers<br/>the whole road?"}
    C1 -->|"no"| C2{"Own lane in the<br/>left half of the road?"}
    C2 -->|"no"| C3{"Own lane jumped<br/>&gt; 1 m to the left?"}
    C3 -->|"no"| C4{"Own lane &gt; 0.7 m left of<br/>the remembered position?"}
    C4 -->|"no"| OK["✔ Use the AI's own lane"]

    C1 -->|"yes"| BAD["✘ Don't trust the AI's lane"]
    C2 -->|"yes"| BAD
    C3 -->|"yes"| BAD
    C4 -->|"yes"| BAD

    OK --> L{"Agrees with edge estimate<br/>and road is straight?"}
    L -->|"yes"| LEARN["Learn: distance from lane centre<br/>to left edge and to right edge<br/>(slow average, ~1.5 s)"]

    BAD --> M{"Distances<br/>remembered?"}
    M -->|"yes"| HOLD["Hold the remembered distance to<br/>whichever edge is visible (L, R or both)<br/>HUD: road edge memory"]
    M -->|"no"| GUESS["Use the edge estimate<br/>HUD: road edge (keep right)"]

    LEARN -.-> C4
    LEARN -.-> HOLD
    E1 --> L
    E2 --> L
    E2 --> GUESS
    E1 --> GUESS
```

*Why this is needed: the AI was trained that "own lane" means the lane the camera is in. When the car drifts, the AI's
lane drifts with it, so the AI alone can never say "you are in the wrong lane". The road edges (from the roadside class)
are the fixed reference.*

### 4.4 Training pipeline

```mermaid
flowchart TD
    subgraph COLLECT["Data collection · sim/collect_data.py"]
        AP["CARLA autopilot<br/>random weather, respawn every 300 frames"]
        TOWNS["Town01, 03, 04, 05, 10HD → training<br/>Town02 → held out for testing"]
        BENDS["--bends run: only sharp bends and<br/>single-path corners (2,500 frames)"]
        LBL["Automatic label per frame<br/>road · own lane (projected from the map) · lane marking"]
        AP --> LBL
        TOWNS --> AP
        BENDS --> AP
    end

    LBL --> SAVE[("Saved per frame<br/>rgb/*.jpg · tags/*.png · label/*.png · meta.csv")]

    subgraph DSET["Dataset · perception/dataset.py"]
        RS["+ roadside class (4) made on the fly<br/>from semantic tags: guardrail, fence, wall,<br/>pole, sign, sidewalk, terrain, vegetation..."]
        SN["+ snow at a random level<br/>15 % clear · 30 % heavy · rest 0.2–1.0"]
        AUG["+ augmentation<br/>mirror · brightness/contrast · blur"]
        RS --> SN --> AUG
    end
    SAVE --> RS

    subgraph TRAIN["Fine-tuning · perception/train.py"]
        PRE["SegFormer-B0 pre-trained on Cityscapes<br/>(real street scenes)"]
        FT["AdamW · warm-up + cosine LR · bf16<br/>weighted cross-entropy (markings × 3)"]
        EV["Evaluate on Town02 at clear / light /<br/>medium / heavy snow (IoU per class)"]
        PRE --> FT --> EV
    end
    AUG --> FT

    EV --> M1[("baseline<br/>clear only")]
    EV --> M2[("snow")]
    M2 --> M3[("snow_bends<br/>+ corner data")]
    M3 --> M4[("snow_roadside<br/>+ roadside class · FINAL")]
```

### 4.5 Alpamayo 2 Edge replay (optional comparison)

```mermaid
flowchart LR
    subgraph WIN1["Windows · alpamayo/record.py"]
        R1["Our car drives a snowy route in CARLA"]
        R2["6-camera rig, 576×324<br/>+ ego poses, every 0.5 s"]
        R1 --> R2
    end
    subgraph WSL["WSL Ubuntu · alpamayo/run_alpamayo.py"]
        A1["NVIDIA Alpamayo 2 Edge<br/>vision-language-action model<br/>~5.8 GB GPU, ~4 s per query"]
        A2["Planned path for the next seconds"]
        A1 --> A2
    end
    subgraph WIN2["Windows · alpamayo/make_video.py"]
        V1["Comparison video<br/>red = ours · blue = Alpamayo"]
    end
    R2 -->|"images + poses"| A1
    A2 -->|"paths"| V1
```

*Alpamayo runs only on Linux and needs almost the whole 8 GB GPU, so it cannot run next to CARLA. It plans paths on a
recorded drive instead of steering live. See `alpamayo/SETUP.md`.*

---

## 5. How It Works

### 5.1 Snow generator (`sim/snow.py`)
CARLA has rain and fog but **no snow on the road**, so snow is painted onto the camera image using CARLA's semantic
camera, which says exactly which pixels are road, lane marking, sidewalk or terrain:

- **Road:** blended to white with slight texture. The original brightness is kept as shading, so shadows stay
  attached to the world while driving.
- **Lane markings:** fade out slightly faster than the road and are invisible at heavy snow.
- **Sidewalks / terrain:** brighter snowbanks, so the road edge stays visible (the cue our method uses).
- **Levels:** clear 0 · light 0.35 · medium 0.65 · heavy 1.0. About 35 ms per frame.

### 5.2 Automatic training data (`sim/collect_data.py`, `run_collect.bat`)
- A car drives on autopilot through **six towns** (Town01, 02, 03, 04, 05, 10HD) with random weather. CARLA is
  restarted for every town because map switching can crash CARLA 0.9.15.
- Every 0.25 s it saves the **clean image**, CARLA's **semantic tags**, and a **training label**: background /
  road / **own lane** (projected from CARLA's map) / lane marking. Frames at junctions, or where the car is stopped, are skipped.
- Snow is **not** baked into the images: it is added during training at random levels, so every image can be seen in
  every amount of snow.
- **Total: 12,239 frames (~750 MB).** Town02 (2,000 frames) is held out for testing.
- **Extra corner data** (`run_collect_bends.bat`, `--bends`): 2,500 frames taken only in sharp bends and single-path
  corners (Town01, 03, 04, 05, 10HD), because the first model was weakest exactly there.

### 5.3 Fine-tuning the vision model (`perception/train.py`)
- **Model:** SegFormer-B0 (~4M parameters), pre-trained on Cityscapes (real street scenes); the final layer is replaced
  for our 4 classes (**transfer learning**).
- **Models** (6 epochs ≈ 12 minutes each on an RTX 5060 Laptop GPU):
  - `models/baseline`: clear roads only (used by the conventional car);
  - `models/snow`: random snow levels (with extra heavy-snow samples);
  - `models/snow_bends`: `snow` trained 3 more epochs with the corner data added (repeated 3×);
  - `models/snow_roadside` (**final model**, used by our car): `snow_bends` plus a 5th class, **roadside objects**
    (guardrails, fences, walls, poles, signs, kerbs/sidewalks, terrain, vegetation), 3 epochs, ~25 min. The labels
    come from CARLA's semantic tags, so no new data collection was needed. The trained output for the old 4 classes
    is kept; only the new class starts from scratch.
- **Training details:** AdamW, learning rate 2e-4 with warm-up and cosine decay, batch 8, bfloat16 mixed precision,
  class weights favouring thin lane markings, random flips, brightness and blur.

**Held-out results (Town02, IoU per class):**

| Snow | Clear-trained: road | own lane | markings | Snow-trained: road | own lane | markings |
|---|---|---|---|---|---|---|
| clear | 75.9 % | 87.1 % | 82.6 % | 74.0 % | 86.1 % | 78.9 % |
| light | 75.0 % | 87.1 % | 79.7 % | 75.1 % | 86.9 % | 78.6 % |
| medium | 75.4 % | 87.6 % | 60.2 % | 76.4 % | 87.3 % | 71.5 % |
| heavy | 73.4 % | 87.3 % | **14.5 %** | 75.9 % | 87.0 % | **57.4 %** |

Final model `snow_roadside`, heavy snow: road 76.3 % · own lane 87.3 % · markings 60.8 % · **roadside 86.7 %**.

**Findings:**
- Lane-marking detection **collapses in snow** for the clear-trained model (83 % → 15 %), as the paper describes.
  Snow training brings heavy-snow marking detection to 57 %: the model learns to infer where hidden lines are.
- Both models find **their own lane** at ~87 % even in heavy snow: they learn the lane from the **road's shape**
  (kerbs, snowbanks), not only from the paint. This is why our car steers by the lane and road structure rather than by markings.

### 5.4 Bird's-eye view (`lanes/birdseye.py`)
The camera's position and angle are known exactly, so the model's output is warped into a top-down map of the road in
metres (inverse perspective mapping, flat-road assumption; 3–30 m ahead, ±15 m sideways, 10 cm per pixel).

### 5.5 Bézier lane estimation (`lanes/bezier.py`, `lanes/estimator.py`)
Following the SnowyLane paper (eq. 1–9), adapted to the simulator's roads:

1. **Lane marching:** the AI's own-lane area is followed step by step from the car: measure the lane *across* the
   current direction, move 1 m along its middle, turn with it, repeat. This works on straight roads and in 90° corners.
2. **Fit cubic Bézier curves** through the left and right lane boundaries (least squares, chord-length parameterisation)
   and **shift them inward** by half the lane width → lane centre (used where the curve fits the measured middle).
3. **Road edges, the paper's "infrastructure" idea:** the whole road is followed the same way. Its edges are where
   road meets **roadside objects** (guardrails, kerbs, poles, trees), which stay visible in snow. On a two-way road the
   right-hand lane is a quarter of the road width in from the right edge.
4. **Lane memory** (why our car does not drift into the oncoming lane):
   - The AI's "own lane" is, by how it was trained, *the lane the camera is in*. If the car drifts, the green lane
     drifts with it, so the AI alone cannot notice the car is in the wrong lane.
   - While the AI's lane and the road edges agree on a straight road, the car **remembers its distance to the left and
     right road edge** (Town02: ≈ 2 m to the right edge, ≈ 6–7 m to the left edge, which includes the sidewalk).
   - The AI's lane is **not trusted** when it covers the whole road, lies in the left half of the road, jumps left, or
     is more than 0.7 m left of the remembered position. The car then **holds the remembered distance to whichever
     edge it can see**: in a right turn usually only the left one (HUD: "road edge memory (L)").
5. **Smoothing** over time; the last good centre is held for up to 1.5 s if everything is lost.

Offline checks on synthetic roads: straight and curved lanes recovered within 3–20 cm; a car drifting 0.8–2 m into the
oncoming lane (with the AI's lane following it and the right edge out of view) is put back on the correct lane within 5 cm.

**Conventional mode** (`--lanes markings`): uses only the nearest painted marking on each side, shifted inward by half a lane width.
This is how classic lane-keeping systems work, and the baseline lane detectors in the paper detect markings the same way.

### 5.6 Driving control (`control/controllers.py`)
- **Steering:** pure pursuit towards a point on the lane centre 6–14 m ahead (further at higher speed), lightly smoothed.
- **Speed:** PID to 35 km/h in clear weather, lower as snow increases (≈ 20 km/h at heavy snow), and when the lane is
  lost. **Before bends** it slows down so the sideways acceleration stays below 1 m/s² (≈ 12 km/h in a tight town corner).
- **Synchronous mode:** the simulation waits for the AI on every step, so model speed never affects driving quality.
- **Scoring (not used for driving):** the car's distance from the centre of its **route lane**: the lane it started in,
  followed along CARLA's map, and at each junction the lane the navigation chose. Entering any other lane, including the
  oncoming one, counts as leaving the lane. The run stops if the car stays outside its lane for 4 s, collides, or
  reaches the end of the route.

### 5.6b Junctions: navigation route (`sim/route.py`)
A camera cannot decide which way to go at a junction, and lane edges and markings disappear inside one. Like a real
car following its GPS, the car gets a **navigation route** from CARLA's road map:

- At the start, the route is planned along the road (1 m steps). At each junction one way is chosen by `--route`:
  `straight` (default, otherwise random), `random`, `left`, `right`, a list such as `left,straight,right`
  (one per junction), or `none` (camera only, the old behaviour).
- **On normal roads the car steers by camera + AI** exactly as before; its lane path is only cut short at the next
  junction, so a junction ahead no longer causes a false "sharp bend" and braking.
- **From 10 m before a junction until 4 m after it, the car follows the route** (same pure-pursuit controller,
  ≤ 15 km/h). HUD: "Lane found from: navigation route: left (junction)" and "GPS: next junction left in 23 m".
- **After the junction** the lane logic starts fresh on the new road (lane memory is relearned there).
- **The conventional car stays camera-only** (no navigation, `--route none`), as a classic lane-keeping system.
  `--route auto` (the default) picks `straight` for our car and `none` for the conventional car; the launcher always
  runs the conventional car without navigation.

Offline check on a test map with a 4-way junction: straight, left and right are each driven correctly, ≤ 0.5 m from the
route lane.

### 5.7 Demo (`demo/run_demo.py`, `demo/make_video.py`)
Each run records a 1280×720 video: chase camera, the car's camera with what the AI detected and the planned path,
top-down lane view, and live stats (snow level, speed, steering, lane source, distance without leaving the lane,
offset from the true centre, IN LANE / LEFT THE LANE). Two runs are combined side by side.

### 5.8 Real video (`demo/run_video.py`)
The same perception on **recorded real winter driving**, e.g. the CADC dataset (Canadian Adverse Driving Conditions,
University of Waterloo): frame → AI → bird's-eye view → lane estimation (Bézier + lane memory) → our lane drawn on the
video. There is no simulator and no snow painter (the snow is real), and nothing is steered.

- **Camera:** the dataset's calibration file (`calib/00.yaml`: lens and distortion) undistorts the image, which is then
  scaled and cropped to the 640×360 frames the AI was trained on. Where the camera sits on the car (height, pitch, yaw)
  is not in that file, so it is **lined up once** by eye: `--calibrate` shows a frame with a 3.5 m lane grid and
  sliders until the grid matches the real road. The same values work for every sequence from that car.
- **Bonnet:** the car's bonnet is in the picture; `--hood` marks where it starts and the lane estimation ignores
  everything below it.
- **Wider lanes in real snow:** on a snowy street without markings the AI marks the whole driven area between the
  snowbanks (~5 m), so the "own lane = whole road" limit is 5.5 m here (`--max-lane-width`; 4.6 m in CARLA).
- **Output:** a 1280×720 video: real image with our lane (green strip, red centre, blue edges; dashed while the lane
  is held), what the AI sees, the bird's-eye view, and the lane source per frame. At the end it prints on how many
  frames the lane was found.
- **No score in metres:** CADC has no lane labels, so this is a visual check of how the simulator-trained AI
  transfers to real snow, plus the share of frames where the lane was found.

| CADC sequence | Conditions | Lane found |
|---|---|---|
| 2019_02_27/0059 | snow-covered city street, no visible markings, falling snow | **100 % of frames** |
| 2018_03_06/0016 | wet road, grey day, traffic | follows the lane, including with cars close ahead; held through a junction |

The launcher's **Real video** tab does the same with buttons (choose a folder or file, line up the camera, run).

---

## 6. Technology Stack

| Area | Technology |
|---|---|
| Simulator | **CARLA 0.9.15** (Windows package, Unreal Engine 4.26) |
| Language | **Python 3.10** (managed with `uv`) |
| Deep learning | **PyTorch 2.11** (CUDA 12.8 build, required by the RTX 5060) |
| Vision model | **SegFormer-B0** via Hugging Face **transformers 5.x** (`nvidia/segformer-b0-finetuned-cityscapes-512-1024`) |
| Image processing | **OpenCV**, **NumPy** |
| Curve fitting | **NumPy** (least-squares Bézier) |
| OS | **Windows 11** (no WSL needed) |

## 7. Hardware

| Laptop | GPU | Used for |
|---|---|---|
| A | RTX 5060 Laptop, 8 GB | Everything: CARLA, data collection, training, demo runs |
| B | RTX 4050 Laptop, 6 GB | Code development |

Typical load on laptop A: CARLA at 640×360 ≈ 2.4 GB GPU memory. Run on mains power in performance mode; on battery
the GPU was capped at 40 W.

---

## 8. Setup

### Setup on a new PC (checklist)

Windows with an NVIDIA RTX GPU. Keep everything in one parent folder; the launcher and the `.bat` files then find
CARLA and the Python environment by themselves:

```
C:\Pulsemo\                  (any name)
├── snowdrive\               ← git clone of this repository
│   ├── .venv\               ← Python environment (step 4, not in git)
│   └── models\              ← trained models (copy, not in git)
└── WindowsNoEditor\         ← CARLA 0.9.15 (+ AdditionalMaps for Town06 / Town07)
```

- [ ] **Clone** the repository into the parent folder: `git clone https://github.com/02-tharuns/snow-road-autopilot snowdrive`
- [ ] **CARLA 0.9.15** into `WindowsNoEditor` next to it (steps 1–3 below). Anywhere else works too: pick
      `CarlaUE4.exe` once with the **…** button in the launcher, it is remembered.
- [ ] **Python 3.10 from python.org** and the `.venv` (step 4 below), about 10 minutes.
- [ ] **Models**: copy the `models` folder (`snow_roadside`, `baseline`, `snow`) from the RTX 5060 laptop into
      `snowdrive\models`. They are too large for git; to share them, zip the folder and attach it to a GitHub Release.
- [ ] **Start**: double-click `run_gui.bat`. The Simulator box shows the Python found (green dot, "GPU") and the
      CARLA path; **Start CARLA**, then **Run demo**.
- [ ] Optional, for real video: copy a CADC sequence (`image_00` folder + the date's `calib` folder).

Data collection (`run_collect*.bat`) and training write to `C:\Pulsemo\data` by default; change `OUT` in the `.bat`
files or `--data` / `--out` if the PC uses other folders.

### Step by step

1. Download **`CARLA_0.9.15.zip`** (the Windows **package**, not "Source code") from the links in the release
   description at <https://github.com/carla-simulator/carla/releases/tag/0.9.15>. Extract it to e.g. `C:\Pulsemo\WindowsNoEditor`.
2. If CARLA reports **"DirectX Runtime required"**, install Microsoft's DirectX End-User Runtime
   (<https://www.microsoft.com/en-us/download/details.aspx?id=35>).
3. Set `CarlaUE4.exe` and `CarlaUE4\Binaries\Win64\CarlaUE4-Win64-Shipping.exe` to **High performance (NVIDIA)** in
   Windows Settings → Display → Graphics.
4. Python environment, **inside the project folder** as `.venv` (git ignores it). CARLA 0.9.15 needs **Python 3.10**:
   install **Python 3.10.11 from python.org** (64-bit; not uv's Python, whose unsigned files Windows Smart App Control
   can block). Then, in the `snowdrive` folder:
   ```
   py -3.10 -m venv .venv
   .venv\Scripts\python -m pip install -r requirements.txt
   .venv\Scripts\python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
   ```
   `requirements.txt` pins the tested versions. The launcher and the `.bat` files find the environment by themselves
   (`.venv` in the project, else a `snowdrive-env*` folder next to it), so no paths need to be set.
5. Start CARLA **without** `-quality-level=Low` (low-quality mode crashed CARLA in several towns):
   ```
   C:\Pulsemo\WindowsNoEditor\CarlaUE4.exe -ResX=640 -ResY=360
   ```

## 9. How to Run

### Graphical launcher (easiest)

Double-click **`run_gui.bat`** (or run `python -m gui.launcher` from the project folder).

| Area | What it does |
|---|---|
| **1 · Simulator** | Shows whether CARLA is running (green / red); **Start CARLA** launches it at 640×360. Shows the CARLA path and the Python environment used for the runs (found automatically; **…** to choose another, remembered) |
| **2 · Scenario** | Car: **ours**, **conventional**, or **both** (one after the other); map; start point (seed, 🎲 random); run length; cruise speed; **what to do at junctions** (straight / random / left / right / camera only). Each map fills in sensible defaults |
| **3 · Snow** | Final snow level, seconds of clear road first, seconds for the snow to come in; live window on/off |
| **Run demo** | Runs the drive(s); the output and a **results table** (green = never left the lane, red = left the lane) appear on the right. Double-click a result to play its video |
| **Side-by-side video** | Conventional left, ours right; made automatically after a "both" run |
| **Real video** tab | The same lane AI on a recorded winter video (`demo/run_video.py`): choose an image **folder** (CADC: `...\image_00\data`; the date's `calib\00.yaml` is found by itself) or a video **file** (then set the field of view). **Line up camera…** once per car / camera: match the road grid, set the bonnet line, press `q`; the values are filled in. **Run on video** draws our lane on the real footage; the table shows on how many frames the lane was found. All values are remembered |

**Live window controls** (while the car drives):

| Control | Effect |
|---|---|
| **Snow % slider** / `+` `-` | Change the snow level live. The slider follows the automatic schedule until you touch it; then you control the snow |
| `o` | AI overlay on / off: what the camera sees vs. what the AI understands |
| `p` | Pause / continue |
| `q`, `Esc` or closing the window | Stop the run (the video so far is saved) |

### Command line

All commands are run from the `snowdrive` folder with `.venv\Scripts\python`
(written as `python` below).

| Step | Command | Time |
|---|---|---|
| Preview the snow effect | `python -m sim.preview_snow --town Town04` | — |
| Collect training data (starts/stops CARLA itself) | `run_collect.bat` (or `run_collect.bat Town03 Town02` for some towns) | ~35 min |
| Train the clear-trained model | `python -m perception.train --snow none --out models\baseline` | ~12 min |
| Train the snow-trained model | `python -m perception.train --snow random --out models\snow` | ~12 min |
| Collect extra corner data | `run_collect_bends.bat` | ~25 min |
| Add corner data | `python -m perception.train --snow random --init models\snow --data C:\Pulsemo\data\raw,C:\Pulsemo\data\bends --extra-repeat 3 --epochs 3 --lr 6e-5 --out models\snow_bends` | ~25 min |
| Add the roadside class (final model) | `python -m perception.train --classes 5 --snow random --init models\snow_bends --data C:\Pulsemo\data\raw,C:\Pulsemo\data\bends --extra-repeat 3 --epochs 3 --lr 1e-4 --out models\snow_roadside` | ~25 min |
| Evaluate a model per snow level | `python -m perception.train --eval-only --out models\snow_roadside` | ~2 min |
| Test driving with perfect labels | `python -m demo.run_demo --model gt --label "Ground truth test"` | ~1 min |
| Conventional car, Town04 | `python -m demo.run_demo --model models\baseline --lanes markings --seed 7 --label "Conventional Town04 seed7"` | ~1 min |
| Our car, Town04 | `python -m demo.run_demo --model models\snow_roadside --lanes ego --seed 7 --label "Ours Town04 seed7"` | ~1.5 min |
| Conventional car, Town02 | `python -m demo.run_demo --model models\baseline --lanes markings --town Town02 --clear-dist 80 --duration 35 --snow-delay 3 --snow-ramp 12 --label "Conventional Town02"` | ~1 min |
| Our car, Town02 | `python -m demo.run_demo --model models\snow_roadside --lanes ego --town Town02 --clear-dist 80 --duration 35 --snow-delay 3 --snow-ramp 12 --label "Ours Town02 unseen"` | ~1 min |
| Side-by-side video | `python -m demo.make_video demo_conventional_town04_seed7.mp4 demo_ours_town04_seed7.mp4 --out snowdrive_demo_town04.mp4` | seconds |
| Real video: line up the camera (once) | `python -m demo.run_video --input C:\Pulsemo\cadc_small\2019_02_27\0059\image_00\data --calib C:\Pulsemo\cadc_small\2019_02_27\calib\00.yaml --calibrate` | 1 min |
| Real video: our lane on CADC | `python -m demo.run_video --model models\snow --input C:\Pulsemo\cadc_small\2019_02_27\0059\image_00\data --calib C:\Pulsemo\cadc_small\2019_02_27\calib\00.yaml --fps 10 --height 1.57 --pitch 0.1 --yaw 1.0 --crop-y 0.80 --hood 0.77 --label "Ours on CADC 0059" --realtime` | ~15 s |

Useful demo options: `--seed` (start point), `--town`, `--speed`, `--snow-delay`, `--snow-ramp`, `--duration`,
`--route` (junctions: `straight`, `random`, `left`, `right`, `left,straight,...`, `none`), `--junction-speed` (15 km/h); tuning:
`--steer-smooth` (0.5), `--lane-smooth` (0.35), `--a-lat` (1.0 m/s², bend speed), `--keep-right` (0.7 m, lane-memory trigger).
Real video options: `--fov` (a dashcam video without calibration file), `--start`, `--every`, `--max-frames`,
`--lanes markings` (conventional), `--max-lane-width` (5.5 m), `--no-show`.

---

## 10. Repository Structure

```
snowdrive/
├── run_collect.bat          # data collection, one fresh CARLA per town
├── run_collect_bends.bat    # extra data from sharp bends and corners only
├── run_gui.bat              # starts the graphical launcher
├── find_python.bat          # finds the Python environment (.venv, else snowdrive-env* next to the project)
├── gui/
│   └── launcher.py          # Tkinter launcher: simulator tab + real video tab, results table, side-by-side video
├── requirements.txt         # pinned package versions (+ the PyTorch install line)
├── .gitattributes           # keeps .bat files in Windows line endings
├── sim/
│   ├── common.py            # CARLA connection, sync mode, cameras, projection, own-lane labels
│   ├── snow.py              # snow-covered road effect
│   ├── preview_snow.py      # live preview with snow slider
│   ├── collect_data.py      # autopilot data collection
│   └── route.py             # navigation route through junctions (like GPS) + route-lane scoring
├── perception/
│   ├── dataset.py           # dataset with snow added on the fly
│   ├── train.py             # SegFormer-B0 fine-tuning + per-snow-level evaluation
│   └── infer.py             # model wrapper for the driving loop
├── lanes/
│   ├── birdseye.py          # top-down view
│   ├── bezier.py            # Bézier fit / shift (paper eq. 1–9)
│   └── estimator.py         # lane centre: own lane + road edges + lane memory, or markings only
├── control/
│   └── controllers.py       # pure pursuit + PID
├── demo/
│   ├── run_demo.py          # closed-loop self-driving run + video, live snow slider and keys
│   ├── run_video.py         # our lane on a real recorded video (CADC): camera line-up, bonnet, video + stats
│   └── make_video.py        # side-by-side video
├── alpamayo/                # NVIDIA Alpamayo 2 Edge in replay mode (see alpamayo/SETUP.md)
└── models/                  # trained models (baseline/, snow/, snow_bends/, snow_roadside/)
```

---

## 11. Limitations

- **Synthetic snow:** snow is painted onto camera images using the simulator's labels; it is not physically simulated
  (no falling snow, no slippery roads). Real snow looks more varied.
- **Driving tested in simulation only:** trained in CARLA and driven in CARLA. On real roads the perception was checked
  on **recordings** (CADC), not driven; CADC has no lane labels, so there is no real-world score in metres.
- **Snow effect depends on simulator labels**, which a real car would not have. The AI model itself only sees the snowy image.
- **Conventional baseline** deliberately steers by lane markings only, which is how classic lane keeping works. With our own
  lane-area output, even the clear-trained model would cope better.
- **Junctions use the map, not the camera:** through junctions the car follows a navigation route from CARLA's road
  map (like GPS + HD map in a real car). There is no traffic, so no give-way or traffic-light logic.
- **Lane memory needs a confident start:** the car must first see its lane and the road edges agree on a straight piece
  of road. It assumes right-hand traffic and that the car never changes lanes on purpose.
- **Flat-road assumption** in the bird's-eye view.

## 12. Future Work

- **More real winter footage:** more CADC sequences and other cameras, plus a few hundred hand-labelled real frames
  to measure the real-world accuracy (and to fine-tune on real snow).
- **NVIDIA Alpamayo 2 Edge** live in the loop. It currently runs in **replay mode** (`alpamayo/`): a snowy drive is
  recorded in CARLA, Alpamayo plans paths on the recording in WSL, and a video compares its paths with ours.
- **Lane count from the road width**, shown as "lane 2 of 2" in the HUD, and lane changes on purpose.
- **Behaviour cloning:** an end-to-end AI driver trained to steer directly from camera images.
- **Model optimisation:** ONNX / TensorRT export.
- **More realistic weather:** falling snow, fog, night, and CARLA 1.0 (Unreal Engine 5) on a stronger GPU.

## 13. References

1. J. Gamerdinger et al., *SnowyLane: Robust Lane Detection on Snow-covered Rural Roads Using Infrastructural Elements*,
   arXiv:2511.05108, 2025. <https://arxiv.org/abs/2511.05108>
2. A. Dosovitskiy et al., *CARLA: An Open Urban Driving Simulator*, CoRL 2017. <https://carla.org>
3. E. Xie et al., *SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers*, NeurIPS 2021.
4. R. C. Coulter, *Implementation of the Pure Pursuit Path Tracking Algorithm*, CMU-RI-TR-92-01, 1992.
5. M. Pitropov et al., *Canadian Adverse Driving Conditions Dataset*, IJRR 2021. <http://cadcd.uwaterloo.ca>
5. M. Pitropov et al., *Canadian Adverse Driving Conditions Dataset*, IJRR 2021.

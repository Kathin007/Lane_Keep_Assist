# Lane Keep Assist (LKA) – Team Asterix, aBAJA 2027

A camera-based system that teaches a computer **where the road is and where the lane lines are**, so an autonomous buggy can stay inside its lane.

Built by the Software & Perception sub-team of **Team Asterix** for the SAE India **aBAJA 2027** competition.

---

## What does it do? (in plain words)

1. The camera sees the path in front of the vehicle.
2. A small neural network colours every pixel as one of three things:
   - **road** – the drivable area between the lines
   - **lane** – the painted lane line
   - **background** – everything else (trees, grass, walls)
3. Later stages (planning and steering control) use that road/lane picture to keep the vehicle between the lines.

This repository is the **"seeing" part**: label pictures, train the network, and test it on video.

## Example

The left picture is a frame from our campus test video. The right picture shows how we teach the network: in the labelling tool (CVAT) we trace the **road** (polygon) and the **lane lines** (lines) by hand.

| Camera frame (input) | Our labelling in CVAT |
|---|---|
| ![Unannotated frame](docs/images/unannotated_image.jpg) | ![Annotated frame in CVAT](docs/images/annotated_image.png) |

## Why it matters for the competition

The aBAJA rulebook's Lane Keep Assist event asks the vehicle to steer itself at about 30 km/h and stay inside a 3.5 m lane. Staying inside is scored by time, and the run is disqualified if all four wheels leave the lane. The vehicle must therefore know where the lane is, and that is what this model provides.

## How it works

```
 video  ->  frames  ->  label in CVAT  ->  training set  ->  train  ->  predict on video
 (01)        (01)           (you)             (02, 03)        (04)          (05)
```

| Step | Script | What it does |
|---|---|---|
| 1 | `scripts/01_extract_frames.py` | Cuts a video into still pictures to label |
| 2 | `scripts/02_cvat_to_dataset.py` | Turns the CVAT export into training masks (0 = background, 1 = road, 2 = lane) |
| 3 | `scripts/03_make_split.py` | Splits the labelled pictures into training and validation sets |
| 4 | `scripts/04_train.py` | Trains the network (U-Net with a MobileNetV2 encoder) |
| 5 | `scripts/05_predict.py` | Runs the trained model on a video, and picks the frames it is least sure about to label next |
| – | `scripts/lane_common.py` | Shared helpers (classes, colours, model loading) |

## Quick start

**1. Install** (Python 3.10 or newer):

```bash
pip install -r requirements.txt
```

**2. Try the trained model on a video** (a first model is included in `weights/`):

```bash
python scripts/05_predict.py --weights weights/best.pt --video my_video.mp4 --out result.mp4
```

Add `--zed-left` if the video is a ZED camera side-by-side recording.

**3. Train your own model:**

```bash
# cut the video into frames
python scripts/01_extract_frames.py --video my_video.mp4 --prefix A

# label frames/round1 in CVAT with two labels: road (polygon) and lane (polyline)
# export as "CVAT for images 1.1" -> round1.zip

python scripts/02_cvat_to_dataset.py --export round1.zip --frames frames/round1
python scripts/03_make_split.py
python scripts/04_train.py --name run1
```

The result is saved in `runs/run1/best.pt`. Open `dataset/preview/` after step 2 and check that the labels look right before you train.

**4. Improve the model (round 2):** run `05_predict.py` with `--frames` on new frames. It writes `round2/prelabels.xml` with draft labels, which you load into CVAT and only correct. This is faster than labelling from scratch.

## Current results

The first model (`weights/best.pt`) was trained for 80 epochs on **31 labelled frames** and checked on 8 frames that it never trained on.

| Class | IoU |
|---|---|
| background | 0.93 |
| road | 0.68 |
| lane | 0.43 |
| **mean (mIoU)** | **0.68** |

IoU is the overlap between the model's answer and our hand labels (1.0 is perfect). The lane lines are the hardest part because they are thin.

**This is an early version.** It uses one video from a single campus path, and only 8 frames to test on, so these numbers are rough. More labelled frames from different places and lighting (sun, shade, wet ground) are the next step.

## Known limits and next steps

- Trained on a small dataset from one location.
- Some lane paint in the training frames is not yet labelled.
- "Road" means the corridor between the two lines, not the whole tarmac.
- The campus training path is not the rulebook LKA reference track.
- Still to do: label more video, connect the output to the planner and steering controller, and test in simulation (IPG CarMaker) and on the vehicle.

## Repository layout

```
Lane_Keep_Assist/
├── README.md
├── requirements.txt
├── scripts/            the five pipeline steps + shared helpers
├── weights/            first trained model, its settings and training log
└── docs/images/        pictures used in this README
```

## Team

Team Asterix – Software & Perception, aBAJA 2027.

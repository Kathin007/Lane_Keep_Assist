<div align="center">

# 🛣️ Lane Keep Assist

### Camera-based lane and road segmentation for an autonomous Baja buggy

**Team Asterix · Software & Perception · SAE India aBAJA 2027**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-U--Net%20%2B%20MobileNetV2-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-video%20pipeline-5C3EE8?logo=opencv&logoColor=white)
![Status](https://img.shields.io/badge/status-early%20prototype-orange)
![License](https://img.shields.io/badge/license-MIT-green)

<img src="docs/images/demo.gif" alt="Model output on a road video: camera view on the left, predicted road and lane lines on the right" width="100%">

<sub>Left: camera video. Right: what the model sees. <b>Green</b> = road between the lines, <b>yellow</b> = lane lines.</sub>

</div>

---

## 📌 What is this?

Our buggy has to **steer itself and stay inside its lane**. Before it can steer, it has to *see* the lane.

This repository is that "seeing" part. A small neural network looks at each camera frame and labels every pixel as one of three things:

| Colour | Class | Meaning |
|:---:|---|---|
| 🟩 | **road** | the drivable area between the two lane lines |
| 🟨 | **lane** | the painted lane line |
| ⬛ | **background** | everything else: trees, grass, kerbs, walls |

The repository holds the whole workflow: cut a video into frames, label them, train the model, and test it on video.

## 🎯 Why we built it

In the aBAJA **Lane Keep Assist** event the vehicle steers itself at about 30 km/h inside a 3.5 m wide lane. The score depends on how long it stays inside, and the run is disqualified if all four wheels leave the lane. Reliable lane perception is the first requirement.

## 🖼️ Results

**A road the model was not trained on.** All training frames came from one campus video. This clip was recorded at a different place:

![Result on a new road](docs/images/result_new_road.jpg)

**Heavy tree shadows on a campus path.** Shadows are the hardest condition for us, because a shadow edge can look like a line:

![Result under tree shadows](docs/images/result_campus_shadows.jpg)

<sub>The <code>confidence</code> number is the model's average certainty for that frame. It is not an accuracy score.</sub>

### Numbers

Measured on 8 hand-labelled frames that were kept out of training:

| Class | IoU |
|---|:---:|
| background | 0.93 |
| road | 0.71 |
| lane | 0.47 |
| **mean (mIoU)** | **0.71** |

IoU is the overlap between the model's answer and our hand label (1.0 is a perfect match). Lane lines score lowest because they are only a few pixels wide.

> The table and curve are from the first training run (`run1`). The weights in this branch are `run2`: `run1` fine-tuned with 53 more frames taken in tree shade. On 15 hand-marked frames kept out of training it finds 97% of the lane paint, `run1` found 86%.

<img src="docs/images/training_curve.png" alt="Validation IoU per class over 80 training epochs" width="85%">

> [!NOTE]
> This is an **early prototype**. It was trained on only 31 frames from a single video, and 8 test frames is a very small sample, so treat the numbers as rough. The pictures above are examples, not a guarantee for every road.

## ⚙️ How it works

```mermaid
flowchart LR
    A[🎥 Video] --> B[01 · Extract frames]
    B --> C[✏️ Label in CVAT]
    C --> D[02 · Build dataset]
    D --> E[03 · Train / val split]
    E --> F[04 · Train model]
    F --> G[05 · Predict on video]
    G -. least-sure frames + draft labels .-> C
```

| Step | Script | What it does |
|:---:|---|---|
| 1 | [`01_extract_frames.py`](scripts/01_extract_frames.py) | Cuts a video into still frames to label |
| 2 | [`02_cvat_to_dataset.py`](scripts/02_cvat_to_dataset.py) | Turns the CVAT export into pixel masks (0 background, 1 road, 2 lane) |
| 3 | [`03_make_split.py`](scripts/03_make_split.py) | Splits the frames into training and validation sets |
| 4 | [`04_train.py`](scripts/04_train.py) | Trains the network |
| 5 | [`05_predict.py`](scripts/05_predict.py) | Runs the model on a video, and picks the frames to label next |
| 6 | [`06_drive.py`](scripts/06_drive.py) | Turns the mask into a lane path in metres and a steering angle (see [Steering](#-steering)) |
| – | [`lane_common.py`](scripts/lane_common.py) | Shared helpers |

### How we label

We trace the **road** as a polygon and the **lane lines** as lines in [CVAT](https://www.cvat.ai/), a free labelling tool.

| Camera frame | Labelled in CVAT |
|:---:|:---:|
| ![Camera frame](docs/images/unannotated_image.jpg) | ![The same kind of frame labelled in CVAT](docs/images/annotated_image.png) |

### The model

```mermaid
flowchart LR
    I[Image<br/>480 × 288] --> E[Encoder<br/>MobileNetV2<br/>pretrained on ImageNet]
    E --> D[Decoder<br/>U-Net]
    E -. skip connections<br/>keep fine detail .-> D
    D --> M[Mask<br/>road / lane / background]
```

- **Encoder (MobileNetV2):** already knows edges, textures and shapes from ImageNet, so we need few labelled frames.
- **Decoder (U-Net):** rebuilds a full-size mask. Its skip connections bring back the fine detail needed for thin lane lines.
- **Size:** about 6.7 million parameters (26 MB), chosen to suit a Jetson Orin Nano on the vehicle.
- **Training:** class-weighted cross-entropy + Dice loss, AdamW, 80 epochs, with random synthetic shadows added to the training images.

## 🛞 Steering

```mermaid
flowchart LR
    M[Mask] --> G[Lane lines in metres] --> C[Lane centre path] --> P[Pure pursuit] --> S["S:&lt;angle&gt; message"]
    G -. one line missing: visible line + half a lane .-> C
    C -. lane lost: wheels return to straight .-> P
```

- [`lane_geometry.py`](scripts/lane_geometry.py) projects the lane pixels onto the ground. If only one line is visible, the centre is that line shifted by half a lane width.
- [`pure_pursuit.py`](scripts/pure_pursuit.py) aims at a point on the path ahead and gets the wheel angle from the wheelbase. It looks further ahead on a straight and shortens the look-ahead when the lane itself bends, so that it does not cut the corner.
- [`steering_link.py`](scripts/steering_link.py) sends `S:<angle>` 50 times a second. `+` means steer right.

```bash
python scripts/06_drive.py --weights weights/best.pt --video my_video.mp4 --show    # shows the path and angle, sends nothing
python scripts/06_drive.py --weights weights/best.pt --video my_video.mp4 --smooth  # every picture at normal speed
python -m pytest tests    # includes simulated drives through the rulebook turns and sharp 90 degree turns
```

> [!WARNING]
> The values in [`scripts/vehicle.yaml`](scripts/vehicle.yaml) marked `CONFIRM` are placeholders. Distances and steering angles are wrong until they are measured, and `--port` refuses to send commands until `confirmed` is `true`. Do the first test with the wheels off the ground, and check that a positive angle turns them right. This has not run on a Jetson, a live ZED camera or the vehicle yet.

The one-line fallback idea comes from [tsiggi/LaneAssist](https://github.com/tsiggi/LaneAssist): "VROOM - BFMC 2023 Competition Project", contributed by Christos-Alexandros Tsingiropoulos.

## 🚀 Quick start

**1. Install**

```bash
git clone https://github.com/Kathin007/Lane_Keep_Assist.git
cd Lane_Keep_Assist
pip install -r requirements.txt
```

**2. Try the included model on your own video**

```bash
python scripts/05_predict.py --weights weights/best.pt --video my_video.mp4 --out result.mp4
```

Add `--zed-left` if the video is a ZED camera side-by-side recording.

<details>
<summary><b>3. Train your own model</b> (click to open)</summary>

```bash
# 1) cut the video into frames
python scripts/01_extract_frames.py --video my_video.mp4 --prefix A

# 2) label the pictures in frames/round1 with CVAT
#    labels: road (polygon), lane (polyline)
#    export format: "CVAT for images 1.1"  ->  round1.zip

# 3) build the dataset, split it, train
python scripts/02_cvat_to_dataset.py --export round1.zip --frames frames/round1
python scripts/03_make_split.py
python scripts/04_train.py --name run1
```

Check the pictures in `dataset/preview/` before training. The trained model is saved as `runs/run1/best.pt`.

</details>

<details>
<summary><b>4. Improve it with a second labelling round</b> (click to open)</summary>

```bash
python scripts/05_predict.py --weights runs/run1/best.pt --frames frames/all --skip-labelled dataset
```

This picks the frames the model is least sure about and writes draft labels to `round2/prelabels.xml`. Load them into CVAT, correct them, export, and run steps 2 to 4 again. Correcting drafts is much faster than labelling from scratch.

</details>

## 🗺️ Roadmap

- [x] Labelling and training pipeline
- [x] First model trained on campus video
- [x] Video prediction with overlay
- [ ] Label more videos (new places, sun, shade, wet road)
- [x] Turn the mask into a lane centre-line and lateral offset
- [x] Pure pursuit steering, tested in a simple simulation
- [ ] Measure the vehicle values and test the steering link on the bench
- [ ] Speed test on the Jetson, and a real speed signal
- [ ] Test in simulation (IPG CarMaker), then on the vehicle with the ZED 2i camera

## ⚠️ Known limits

- Small dataset: 39 labelled frames from one video.
- Some lane paint in the training frames is still unlabelled.
- "Road" means the corridor between the two lines, not all of the tarmac, so the green area can stop short of the lines.
- The steering has only been tested in a simple simulation without tyre slip, not on the vehicle.

## 📁 Repository layout

```
Lane_Keep_Assist/
├── scripts/          the pipeline steps, steering, vehicle values and shared helpers
├── tests/            steering tests
├── weights/          trained model (best.pt), its settings and training log
├── docs/images/      pictures used in this README
├── requirements.txt
└── LICENSE
```

## 👥 Team

**Team Asterix**, Software & Perception sub-team, PSG Institute of Technology and Applied Research.
Built for SAE India aBAJA 2027.

Released under the [MIT License](LICENSE).

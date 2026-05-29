# SSGTrack: Spatial-temporal Scene Graph Generation for Open-Vocabulary Multiple Object Tracking

Official implementation of **SSGTrack**, a spatial-temporal scene graph based framework for **open-vocabulary multiple object tracking (OV-MOT)**.

SSGTrack addresses the limitation of appearance-only association in open-vocabulary MOT by explicitly modeling proposal-level spatial-temporal relationships across adjacent frames. Instead of relying only on cosine similarity between object embeddings, SSGTrack constructs a **Spatial-temporal Scene Graph (SSG)**, where nodes represent detected objects and edges represent frame-level association probabilities. In addition, a **Context-aware Contrastive Learning (CCL)** strategy is introduced to mine discriminative background-aware negative samples, improving robustness under occlusion, appearance ambiguity, and background interference.

## News

- [ ] Code will be released.
- [ ] Pretrained models will be released.
- [ ] Inference and evaluation scripts will be released.
- [ ] Training instructions will be updated.

## Highlights

- **Open-vocabulary MOT**: Tracks both base and novel object categories in open-world scenarios.
- **Spatial-temporal Scene Graph**: Reformulates object association as graph connectivity prediction across adjacent frames.
- **Momentum Relationship Flow Transfer (MRFT)**: Dynamically fuses proposal-level relationships from multi-head self-attention layers of the Transformer decoder.
- **Context-aware Contrastive Learning (CCL)**: Learns discriminative negative samples from background features to reduce appearance confusion.
- **Strong generalization**: Evaluated on TAO, BDD100K, and KITTI, including zero-shot cross-domain settings.

## Framework

The overall pipeline of SSGTrack consists of three main components:

1. **Class-agnostic localization and RoI feature extraction**  
   A class-agnostic localizer generates object proposals and RoI-level features for key and reference frames.

2. **Context-aware contrastive representation learning**  
   Positive and negative object queries are refined through multi-head contrastive attention, where positive queries interact with foreground features and negative queries interact with background features.

3. **Spatial-temporal scene graph generation**  
   Proposal-level relationships from the Transformer decoder are aggregated using MRFT. The resulting key-frame and reference-frame relationships are pairwise concatenated and fed into a connection head to predict object associations.

<p align="center">
  <img src="assets/framework.png" width="90%">
</p>

> Please replace `assets/framework.png` with the overview figure from the paper.

## Method Overview

### Spatial-temporal Scene Graph

Given object proposals from a key frame and a reference frame, SSGTrack constructs a spatial-temporal scene graph:

- **Nodes**: detected object proposals.
- **Edges**: association probabilities between objects across adjacent frames.
- **Edge prediction**: learned by a lightweight connection head from fused proposal-level relationships.

This design enables the tracker to exploit object-object relationships, rather than depending only on appearance similarity.

### Momentum Relationship Flow Transfer

Transformer decoder self-attention layers contain rich relational information, but different layers capture different levels of semantics. MRFT progressively fuses these layer-wise relationships using learnable momentum factors, producing more comprehensive and reliable proposal-level relationship representations.

### Context-aware Contrastive Learning

Traditional contrastive learning methods often select negative samples based mainly on spatial overlap, which may be insufficient when background regions are visually similar to target objects. CCL introduces learnable background-aware negative samples and enhances the separation between positive objects and confusing background distractors.

## Main Results

### TAO Validation Set

| Method | TETA | LocA | AssocA | ClsA |
|---|---:|---:|---:|---:|
| OVTrack | 34.7 | 49.3 | 36.7 | 18.1 |
| GLATrack | 37.1 | 54.1 | 38.5 | 18.6 |
| SLAck | 35.5 | 52.2 | 38.9 | 15.6 |
| SSGTrack | 37.2 | 54.3 | 39.1 | 18.2 |
| SSGTrack† | **38.1** | **55.0** | **40.7** | 18.5 |

### BDD100K Validation Set

| Method | TETA | LocA | AssocA | ClsA |
|---|---:|---:|---:|---:|
| OVTrack | 42.5 | 41.0 | 36.7 | 49.7 |
| GLATrack | 45.2 | 42.8 | 40.6 | **52.4** |
| OVTR | 44.3 | 43.1 | 40.1 | 49.8 |
| SSGTrack | 45.0 | 42.7 | 41.1 | 51.2 |
| SSGTrack† | **46.1** | **43.5** | **42.3** | 52.3 |

### KITTI Zero-shot Evaluation

| Method | MOTA | IDF1 | MT | ML | IDs | Frag |
|---|---:|---:|---:|---:|---:|---:|
| OVTrack | 42.1 | 61.6 | 46 | 31 | 226 | 270 |
| GLATrack | 44.1 | 62.8 | 50 | 26 | 218 | 234 |
| SSGTrack | 45.8 | 63.7 | 56 | 24 | 212 | 225 |
| SSGTrack† | **47.2** | **64.5** | **60** | **23** | **202** | **217** |

> † denotes the version using Cascade R-CNN as the detector.

## Installation

```bash
git clone https://github.com/your_username/SSGTrack.git
cd SSGTrack

conda create -n ssgtrack python=3.8 -y
conda activate ssgtrack

pip install -r requirements.txt
```

Please install the required versions of PyTorch, CUDA, MMCV/MMDetection, and other dependencies according to your local environment.

Example:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

## Dataset Preparation

SSGTrack is trained and evaluated on the following datasets:

- LVIS / hallucinated LVIS videos for training
- TAO for open-vocabulary MOT evaluation
- BDD100K for zero-shot MOT evaluation
- KITTI for zero-shot cross-domain evaluation

A suggested directory structure is:

```text
data/
├── LVIS/
├── TAO/
├── BDD100K/
└── KITTI/
```

Please update the dataset paths in the corresponding configuration files before training or evaluation.

## Training

```bash
python tools/train.py \
    configs/ssgtrack/ssgtrack_r50_lvis.py \
    --work-dir work_dirs/ssgtrack_r50_lvis
```

For multi-GPU training:

```bash
bash tools/dist_train.sh \
    configs/ssgtrack/ssgtrack_r50_lvis.py \
    4 \
    --work-dir work_dirs/ssgtrack_r50_lvis
```

## Evaluation

### Evaluate on TAO

```bash
python tools/test.py \
    configs/ssgtrack/ssgtrack_r50_tao.py \
    checkpoints/ssgtrack_r50.pth \
    --eval teta
```

### Evaluate on BDD100K

```bash
python tools/test.py \
    configs/ssgtrack/ssgtrack_r50_bdd100k.py \
    checkpoints/ssgtrack_r50.pth \
    --eval teta
```

### Evaluate on KITTI

```bash
python tools/test.py \
    configs/ssgtrack/ssgtrack_r50_kitti.py \
    checkpoints/ssgtrack_r50.pth \
    --eval mota idf1
```

## Inference

```bash
python tools/inference.py \
    --config configs/ssgtrack/ssgtrack_r50_tao.py \
    --checkpoint checkpoints/ssgtrack_r50.pth \
    --input demo/video.mp4 \
    --output demo/outputs/
```

The output directory will contain tracking results and visualization videos.

## Model Zoo

| Model | Detector | Training Data | TETA | AssocA | Checkpoint |
|---|---|---|---:|---:|---|
| SSGTrack-R50 | ResNet-50 FPN | LVIS | 37.2 | 39.1 | Coming soon |
| SSGTrack-R50† | Cascade R-CNN | LVIS | 38.1 | 40.7 | Coming soon |

## Repository Structure

```text
SSGTrack/
├── configs/
│   └── ssgtrack/
├── datasets/
├── models/
│   ├── ccl/
│   ├── mrft/
│   └── ssg/
├── tools/
│   ├── train.py
│   ├── test.py
│   └── inference.py
├── assets/
├── checkpoints/
├── requirements.txt
└── README.md
```

## Citation

If you find this project useful for your research, please consider citing:

```bibtex
@article{li2026ssgtrack,
  title   = {Spatial-temporal Scene Graph Generation for Open-Vocabulary Multiple Object Tracking},
  author  = {Li, Guangyao and Zhuang, Siping and Jian, Yajun and Yan, Yan and Wang, Hanzi},
  journal = {IEEE Transactions on Pattern Analysis and Machine Intelligence},
  year    = {2026}
}
```

Please update the BibTeX entry after the official publication information is available.

## Acknowledgement

This project builds upon prior studies in open-vocabulary multiple object tracking, scene graph generation, contrastive learning, and Transformer-based object association. We thank the authors of OVTrack, GLATrack, MASA, TAO, BDD100K, KITTI, LVIS, and related open-source projects.

## License

This repository is released for academic research purposes. Please check the license file for details.

## Contact

For questions or discussions, please contact:

- Guangyao Li: `liguangyao@stu.xmu.edu.cn`

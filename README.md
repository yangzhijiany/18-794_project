# 18-794_project

## Dataset ###
### Gym99 Dataset

We use the six giant-circle classes (original labels 77–82) from Gym99-skeleton V2. Our train, validation, and test splits are provided in `splits/gym99/`.

- Download the [Gym99 V2 skeleton annotations](https://huggingface.co/datasets/Lozumi/FineGym-skeleton/blob/main/Gym99-skeleton-V2.pkl) and save the file as `data/Gym99/Gym99-skeleton-V2.pkl`.
- Download the [FineGym RGB MP4 clips](https://huggingface.co/datasets/Lozumi/FineGym-skeleton/tree/main/FineGym-RGB-subactions) and keep the `part1`–`part4` directory structure under `data/Gym99/FineGym-RGB-subactions/`.

See the [FineGym project](https://sdolivia.github.io/FineGym/) and the [Gym99 class list](https://sdolivia.github.io/FineGym/resources/dataset/gym99_categories.txt) for the original annotations and label definitions.

## RGB

We use a ResNet-50 backbone with Gate-Shift-Fuse (GSF) modules for RGB action recognition. For each observation ratio, the model samples 16 frames from the observed part of a video and predicts one of the 15 Penn Action classes. The RGB code is in `RGB/`.

### Pretrained weights

Before training, download the [16-frame ResNet-50 + GSF checkpoint](https://drive.google.com/file/d/1nSjhYvsu56e7a9d9VasGo7bxOrJ5j05f/view?usp=sharing) provided by the [GSF authors](https://github.com/swathikirans/GSF). From the project root, save it with the filename expected by our training code:

```bash
python -m pip install gdown
gdown 'https://drive.google.com/file/d/1nSjhYvsu56e7a9d9VasGo7bxOrJ5j05f/view?usp=sharing' -O something-v1_resnet50_16frames.pth.tar
```

### Training and evaluation

Training is run in JupyterLab using `RGB/training.ipynb`, rather than through a command-line training script. Set the project path in the notebook's first cell, then run the classifier training section followed by the fine-tuning section. Their main calls are:

```python
classifier_best = train_classifier(**classifier_config)
finetune_best = fine_tune_rgb(**finetune_config)
```

First, we freeze the pretrained backbone and train the new 15-class classifier for 8 epochs. We then load the best classifier checkpoint, unfreeze the backbone, and fine-tune the whole model for 12 epochs. Both stages use AdamW, batch size 4, and weight decay `1e-4`. The classifier stage uses learning rate `1e-3`; fine-tuning uses `1e-5` for the backbone and `1e-4` for the classifier. We select the best checkpoint in each stage by mean validation accuracy across the seven observation ratios.

The later notebook sections evaluate both checkpoints on the test set and extract train, validation, and test features from the fine-tuned model. To repeat training, choose new experiment names in the notebook because the training code does not overwrite an existing run.

### Test results

Test accuracy (%) on Penn Action:

| Model | 10% | 20% | 30% | 40% | 60% | 80% | 100% | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen backbone | 40.07 | 61.24 | 67.04 | 69.38 | 72.75 | 76.97 | 74.16 | 65.94 |
| Full fine-tuning | 81.84 | 88.30 | 90.73 | 91.95 | 93.45 | 94.29 | 94.94 | 90.78 |

Full fine-tuning raises the mean accuracy from 65.94% to 90.78%. At 10% observation, accuracy rises from 40.07% to 81.84%; the fine-tuned model exceeds 90% accuracy from 30% observation onward.

### Trained checkpoints and RGB features

Download [rgb_results.tar](https://cmu.box.com/s/5ekkve7t6nt1pkzr5fufjczmavwbuq9v). To use it with the Fusion commands below, download the file to the project root and extract it under `rgb_results/`:

```bash
mkdir -p rgb_results
tar -xf rgb_results.tar -C rgb_results
```

The two checkpoints are `rgb_results/runs/rgb_classifier/classifier_experiment_1/best.pt` and `rgb_results/runs/rgb_finetune/finetune_experiment_1/best.pt`. The fine-tuning folder also contains `features_train.pt`, `features_val.pt`, and `features_test.pt`. These files contain a 2,048-dimensional RGB feature for each video and observation ratio, together with its video ID, ratio, and label.

## Pose

Pose-only model: ST-GCN on the 13 ground-truth Penn Action joints. Code is in `Pose/`.

### Joints and visibility

Joint order in the label files: 0 head, then (right, left) pairs: 1/2 shoulder, 3/4 elbow, 5/6 wrist, 7/8 hip, 9/10 knee, 11/12 ankle. Odd indices are the person's right side, so when mapping COCO keypoints to Penn, COCO `right_shoulder` goes to index 1, `left_shoulder` to index 2, and so on.

The coordinates of joints with `visibility = 0` should not be used (many are placeholders near (0, 0) or copies of the previous frame). We only use visible joints for the statistics, set invisible joints to 0 after normalization and give the visibility to the model as a third channel.

### Preprocessing

Normalization is done inside `PoseModel.forward()`, so the model takes the Dataset output directly:

```python
from Pose.pose_model import PoseModel
model = PoseModel.from_checkpoint("runs/pose/<run>/best.pt").eval()
logits = model(batch["pose"], batch["joint_visibility"])                     # [B, 15]
features = model.extract_features(batch["pose"], batch["joint_visibility"])  # [B, 256]
```

For each clip we only use the 16 sampled frames (they are all inside the observed prefix) and only the visible joints.

- `bbox` (default): centre and scale from the box around the visible joints. The scale is the box diagonal times `fallback_k` (0.259, computed on the training split so that one unit is about one torso length).
- `torso`: centre at the hips, scale = median shoulder-to-hip distance, falls back to the box when the hips or torso are not visible.

The input is `[B, 3, 16, 13]` (x, y, visibility). Training uses horizontal flip (with left/right swap), rotation of up to 15 degrees and scaling between 0.9 and 1.1. `extract_features` returns the pooled 256-d feature before dropout and the classifier (not L2-normalized).

### Training and evaluation

```bash
python -m Pose.check_pose_pipeline
python -m Pose.train_pose train --name bbox_s0 --norm bbox --seed 0
python -m Pose.train_pose test --checkpoint runs/pose/bbox_s0/best.pt --split test
python -m Pose.train_pose features --checkpoint runs/pose/bbox_s0/best.pt --split train
```

Pose training only needs `data/Penn_Action/labels/` and runs on CPU (about one hour per run on one core). If a run is interrupted, running the same command again resumes from `last.pt`. The best checkpoint is chosen by the mean val accuracy over the seven ratios, same as the RGB model.

`test` saves `test_metrics.json` and `predictions_test.csv` next to the checkpoint, with one row per (video, ratio): `sample_id`, `ratio`, `label`, `pred` and `score_<class>` (softmax). Read `sample_id` as a string to keep the leading zeros.

### Results

Test accuracy (%) with ground-truth joints, mean and standard deviation over three seeds:

| Ratio | 10% | 20% | 30% | 40% | 60% | 80% | 100% | Mean |
|---|---|---|---|---|---|---|---|---|
| Pose (ST-GCN) | 88.4 (0.6) | 91.1 (0.1) | 93.1 (0.2) | 94.0 (0.3) | 96.3 (0.3) | 97.7 (0.2) | 97.4 (0.1) | 94.0 (0.2) |

### Trained pose model weights

Our checkpoints, prediction CSVs and pooled features are available in [pose_results.tar](https://cmu.box.com/s/come21aqa8wrw0nr2seolgb4g9sx2frc). Extract it in the project root to get `runs/pose/bbox_s0`, `bbox_s1` and `bbox_s2`. The checkpoint used for fusion is `runs/pose/bbox_s2/best.pt` (val mean 94.86%, feature dimension 256). The same folder has `features_{train,val,test}.pt` with the pooled features for every (video, ratio) (`sample_id`, `ratio`, `label`, `features`).

## Fusion

We L2-normalize and concatenate frozen RGB (2048-d) and pose (256-d) features, then train FC(2304, 256), ReLU and a 15-class classifier. Training uses AdamW for 100 epochs (batch size 64, lr 0.001, weight decay 0.0001), selecting the checkpoint by mean validation accuracy. Code is in `Fusion/`.

```bash
python -m Fusion.train_fusion train --rgb-dir rgb_results/runs --output runs/fusion/matched_s0 --seed 0
python -m Fusion.train_fusion test --rgb-dir rgb_results/runs --checkpoint runs/fusion/matched_s0/best.pt
```

The observation ratio is the fraction of the video prefix available to both encoders. We evaluate the same fusion head at each ratio. For the ablation, use `--mode shuffled` with a new output directory to pair pose with another video at the same ratio.

Test accuracy (%) at seven observation ratios (GT pose; fusion seed 0, pose baseline `bbox_s2`):

| Method | 10% | 20% | 30% | 40% | 60% | 80% | 100% | Mean | nAUC |
|---|---|---|---|---|---|---|---|---|---|
| RGB | 81.84 | 88.30 | 90.73 | 91.95 | 93.45 | 94.29 | 94.94 | 90.78 | 0.9203 |
| Pose | 89.04 | 91.10 | 92.88 | 94.38 | 96.63 | 97.75 | 97.47 | 94.18 | 0.9515 |
| Feature fusion | 93.73 | 95.13 | 96.72 | 96.63 | 98.13 | 98.69 | 98.69 | 96.82 | 0.9733 |
| Shuffled pose | 80.62 | 87.64 | 90.17 | 90.82 | 92.79 | 93.16 | 93.73 | 89.85 | 0.9111 |

nAUC is the trapezoidal area over 10%-100%, divided by 0.9, with accuracy on a 0-1 scale. The original five-ratio proposal results are also saved in `auc.csv`. Run `python -m Fusion.analyze_fusion` to generate the curve, 10%/20% confusion matrices, class analysis and observed-prefix frame examples in `runs/fusion_analysis_rerun/`.

### Trained fusion model weights

Download [fusion_results.tar](https://cmu.box.com/s/t31mw8ybixp1jqjzpdvz89n6v6egxy5e) for checkpoints, configs, predictions and analysis CSVs. Extract it in the project root; the feature fusion checkpoint is `runs/fusion/matched_s0_rerun/best.pt`.


## Shared RGB features for tasks A, B and C

Tasks A, B and C use the same cached RGB features from the GSF model fine-tuned on Gym99 (see Task A below).
Download `gym99_rgb_features_finetuned.tar` from [CMU Box](https://cmu.box.com/s/nzyy0m0yxxcebinrlvwke5lhknjj7oab) and extract it in the project root:

```bash
tar -xf gym99_rgb_features_finetuned.tar   # -> runs/expA/rgb_cache/finetuned/features_{train,val,test}.pt
```

## Task A: midterm baseline on Gym99 (RGB + ST-GCN + fusion)

Task A reruns the midterm method (GSF RGB + ST-GCN + concatenation fusion head) on the six Gym99 giant-circle
classes, as the baseline for B and C. The models and hyperparameters are unchanged; the scripts in
`experiment_A_baseline/` only connect them to Gym99. The RGB model is fine-tuned on Gym99 (64.5% mean val accuracy,
vs. 56.2% with the frozen backbone). As in B and C, the pose models use the nose head joint, a class-weighted loss,
checkpoint selection on val balanced accuracy, and seeds 0-2.

### Results (test balanced accuracy %, mean ± sd over seeds 0-2; chance 16.7)

| Model | Mean | 10% | 20% | 30% | 40% | 60% | 80% | 100% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A: fine-tuned RGB + ST-GCN | 46.4 ± 0.9 | 37.1 | 40.2 | 43.5 | 44.4 | 45.3 | 53.7 | 61.0 |
| A: ST-GCN only | 31.1 ± 1.0 | 25.7 | 27.8 | 29.9 | 26.3 | 29.9 | 33.2 | 44.4 |

The main A, B, and C results all use the same fine-tuned Gym99 RGB feature cache; B and C should be rerun with the
same features before comparing.

### Downloads ([CMU Box](https://cmu.box.com/s/nzyy0m0yxxcebinrlvwke5lhknjj7oab))
Extract in the project root.
- `gym99_rgb_features_finetuned.tar`: shared RGB features for A, B and C (`runs/expA/rgb_cache/finetuned/`).
- `expA_results.tar`: A's checkpoints, metrics and predictions (`runs/expA/`).


## Two-stream pose model (task B: state + motion, with RGB)

Task B splits the pose input into a first-frame state stream and a joint-velocity motion stream and fuses
both with the cached RGB feature, on the six Gym99 giant-circle classes, using only the six-class data and the
shared fine-tuned RGB features of tasks A, B and C. As an additional analysis, a quality-aware fusion learned on
held-out videos combines the RGB and pose predictions (see Results). Task C trains with the same entry (`--lambda-motion > 0`). All files of task B are new and in `Pose/`; no existing file is changed. They
import, without modifying, the Gym99 loader and sampler (`data_process/`), the midterm ST-GCN
(`Pose/pose_model.py`, `Pose/pose_transform.py`) and the GSF backbone (`RGB/RGB_model.py`).

| File | Purpose |
|---|---|
| `Pose/gym_pose.py` | COCO-17 -> Penn-13 joints (also used by `data_process/gym_pose.py`) |
| `Pose/two_stream.py` | state stream, motion stream and fusion head |
| `Pose/train_two_stream.py` | shared B/C entry: prepare, train, eval, features, pretraining on Gym99 |
| `Pose/check_two_stream.py` | correctness checks (must print ALL CHECKS PASSED) |
| `Pose/analyze_two_stream.py` | summary table, attribute analysis, probes, clip-length control |
| `Pose/fetch_gym_rgb.py`, `Pose/extract_rgb_features.py` | download the six-class clips, cache frozen GSF features (ablation) |
| `Pose/quality_fusion.py` | quality-aware fusion of an RGB run and a pose run (additional analysis) |
| `Pose/run_b.sh` | all final B runs in one command |

Data: put `Gym99-skeleton-V2.pkl` in `data/Gym99/` (README top) and the shared RGB features in
`runs/expA/rgb_cache/finetuned/` (section Shared RGB features). RGB videos are needed only for the frozen-feature ablation.

### Joints
`coco17_to_penn13` maps the loader's COCO-17 output to the Penn order used by every pose model:
COCO lists left first, Penn lists right first, so each pair is swapped (COCO `right_shoulder` -> 1,
`left_shoulder` -> 2, ...). The head is the nose by default (`head="nose"`); `head="face_mean"` uses the
mean of the valid face points (nose, eyes, ears) instead. B uses the nose (chosen on val: mean balanced
accuracy 0.267 vs 0.247, one seed); task A uses the same mapping and head through `data_process/gym_pose.py`. Validity comes from `Gym99Dataset` (`min_score`, inside the image). Gym99-V2 keypoint scores are not
probabilities (train range about -1.6 to 16, median 4.3): with the default `min_score = 0.3` about 99.9%
of joints count as valid. Lower scores go with larger frame-to-frame jitter, so a higher threshold may be
worth choosing on val; it is the shared validity rule.

### Model
- State stream: only the first sampled frame (frame 0 of the video), normalized by itself (torso length,
  box fallback), then three spatial graph convolutions on the Penn graph and pooling.
- Head joint: `head="nose"` (default, chosen on val) or `face_mean`. The facing direction that forward
  vs. backward circles depend on in 2D sits in nose vs. ears, which no single head point keeps; `--facing`
  adds it as a channel but did not help in our runs.
- Motion stream: the 16 sampled frames are normalized with one clip-level transform computed from those
  frames (all inside the observed prefix). Input = velocity between consecutive sampled frames,
  `(x[t+1] - x[t]) / real frame gap`, plus a pair-valid channel. Pairs whose two indices are the same
  frame (short prefixes repeat frames) are invalid. Encoder = the midterm ST-GCN.
- Fusion: L2-normalize each stream (and the cached RGB feature if given), concatenate, FC(256), ReLU,
  FC(6), as in the midterm fusion head.
- Motion head: a separate 6-way classifier on the motion feature. Task B trains with
  `--lambda-motion 0` (head present, no gradient); task C uses the same command with `--lambda-motion > 0`.
- Augmentation: rotation (up to 15 degrees) and scale, the same for both streams. No horizontal flip,
  because the cached RGB feature cannot be flipped with the skeleton.

### Commands
`bash Pose/run_b.sh` runs B and the RGB-only control with the shared fine-tuned RGB features for seeds 0-2;
`bash Pose/run_b.sh runs/rgb_frozen frozen` does the same with frozen features, and `PRETRAIN=1` or
`RGB_DROPOUT=0.5` add the ablations below. Step by step:
```bash
python -m Pose.train_two_stream prepare               # caches Penn-13 inputs for all splits
python -m Pose.check_two_stream                       # checks; must print ALL CHECKS PASSED
# final B:
python -m Pose.train_two_stream train --arch b --class-weight balanced --seed 0 --name b_rgb_ft_s0 \
    --rgb-dir runs/expA/rgb_cache/finetuned
python -m Pose.train_two_stream eval --run runs/two_stream/b_rgb_ft_s0 --split test
python -m Pose.train_two_stream features --run runs/two_stream/b_rgb_ft_s0   # state/motion features, all splits
# task C: identical command plus --lambda-motion <value chosen on val>
# additional analysis: quality-aware fusion of the RGB-only run and the pose-only run
python -m Pose.train_two_stream train --arch b --class-weight balanced --seed 0 --name b_w64_s0   # pose only
python -m Pose.quality_fusion --rgb-run runs/two_stream/rgb_only_ft_s0 --pose-run runs/two_stream/b_w64_s0 \
    --name b_qfusion_ft_s0
```
The RGB cache uses the Penn format: `features_{split}.pt` with `sample_id`, `ratio`, `label` and
`features [n, 2048]`, one row for every (video, ratio) of the split, including all seven ratios of the
training videos (training draws one random ratio per video per epoch). Missing rows raise an error.

Defaults follow the midterm pose model: width 64, 120 epochs, batch 32, AdamW (lr 2e-3, weight decay 1e-2),
OneCycle, label smoothing 0.1. Use `--class-weight balanced` (inverse class frequency; class 79 is 56% of
train) when models are compared on balanced accuracy; A, B and C should use the same setting.
Additional options (not used in the reported runs): `--frame body` (rotate each frame so the torso points up,
torso rotation as a channel), `--facing` (nose minus ear midpoint as a channel), `--rel-rotation`,
`--duplicates keep`, `--norm bbox`, `--head face_mean`, `--rgb-dropout p` (zero the RGB feature of a
training sample with probability p). Checkpoints are selected on the mean validation balanced accuracy over the
seven ratios (`--select acc` for plain accuracy). Outputs in `runs/two_stream/<name>/`: `best.pt`,
`config.json`, `history.json`, `{val,test}_metrics.json` (accuracy and balanced accuracy per ratio; for
models with a motion stream also the motion head), `predictions_{split}.csv` (one row per video and ratio
with softmax scores), `logits_{split}.pt` (fused and motion-head logits) and `features_{split}.pt`.

Other `--arch` values: `state` (state stream only), `motion` (motion stream only), `rgb` (the same
fusion head on the RGB feature alone; needs `--rgb-dir`) and `ref` (midterm ST-GCN on positions, flip
off), used as controls.

### Frozen RGB features (ablation)
B uses the shared fine-tuned features. For the ablation with a frozen backbone:
```bash
python -m Pose.fetch_gym_rgb                          # the 2,851 six-class clips (about 850 MB) from Hugging Face
python -m Pose.extract_rgb_features --out runs/rgb_frozen  # needs something-v1_resnet50_16frames.pth.tar (RGB section)
```
`extract_rgb_features` runs the GSF ResNet-50 with its Something-Something V1 weights, frozen, on the 16
frames that `sample_frame` picks from each observed prefix, and averages the 16 frame features (2,048-d),
exactly like `RGBModel.extract_features`. Each video is decoded once for all seven ratios; `--workers`
sets the decoding processes. The output has the Penn format above.

### Pretraining on Gym99 (99 classes, ablation)
```bash
python -m Pose.train_two_stream build-pretrain          # all Gym99 clips except the val/test source videos
python -m Pose.train_two_stream pretrain --name pt_b_w64 --width 64 --epochs 30
python -m Pose.train_two_stream train --arch b --class-weight balanced --seed 0 --name ft_b_w64_s0 \
    --init runs/two_stream/pt_b_w64/pretrained.pt [--rgb-dir <dir>]
```
The pretraining set (25,978 clips, 99 classes) excludes every clip from the 40 YouTube source videos of the
six-class val and test splits (8,825 clips), so nothing from evaluation videos is seen in pretraining.
`--init` loads the state and motion encoders; the fused head and the motion head start new.

### Results (test, balanced accuracy %, mean ± sd over seeds 0-2; chance 16.7)
With the shared fine-tuned RGB features (`runs/expA/rgb_cache/finetuned`); as in A and C, the models are
trained on train and val is used only to select checkpoints:

| Model | Mean | 10% | 20% | 30% | 40% | 60% | 80% | 100% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **B: RGB + state + motion** | **47.5 ± 1.0** | 40.5 | 40.7 | 45.5 | 45.8 | 49.4 | 52.3 | 58.4 |
| B with RGB dropout 0.5 | 47.8 ± 0.9 | 39.8 | 40.8 | 45.6 | 46.4 | 47.6 | 55.4 | 58.8 |
| RGB only (same fusion head) | 46.4 ± 0.2 | 40.6 | 39.8 | 45.2 | 45.8 | 44.5 | 54.2 | 54.5 |

Same protocol for the other tasks: A 46.4 (Task A section), C 47.45 (Task C section). B is ahead of A from 10% to
60% observation (+3.4 at 10%, +4.1 at 60%), A at 80% and 100%.

#### Additional analysis: quality-aware fusion (the fusion layer is trained on val)
The fine-tuned RGB features almost separate the training split (a linear classifier on them reaches 98.5%
balanced accuracy on train, 46.1% on val), so a fusion head trained on train learns to rely on RGB. Pose is still
complementary: on 15% of test samples the pose model is right where RGB is wrong, but its own confidence does not
show when. `Pose/quality_fusion.py` therefore learns the fusion on the validation split, whose RGB features come
from videos the RGB model never saw, and gives it four skeleton-quality measures of the observed prefix (mean
keypoint score, valid-joint fraction, left/right swap rate between frames, limb-length variation) together with
both models' log-probabilities and their products: a multinomial logistic regression whose regularization is
chosen by 5-fold cross-validation grouped by video inside val; the RGB and pose models are unchanged and test is
used once. Because val is used for training here, these results are kept apart from the main comparison and
reported for A's and B's pose models alike:

| Pose model in the fusion | Mean | 10% | 20% | 30% | 40% | 60% | 80% | 100% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B (state + motion) | 48.7 ± 0.4 | 42.8 | 44.2 | 45.6 | 43.0 | 47.9 | 55.2 | 62.3 |
| A (ST-GCN) | 47.3 ± 0.2 | 38.7 | 42.1 | 45.5 | 44.6 | 42.5 | 54.6 | 63.0 |

The fusion raises both A (46.4 -> 47.3) and B (47.5 -> 48.7). The gain needs pose and quality together: with the
same procedure, RGB recalibrated on val gives 47.2, RGB + pose without the quality measures 47.1, and RGB +
quality without pose 46.8.

Ablations with frozen GSF features (`runs/rgb_frozen`):

| Model | Mean | 10% | 20% | 30% | 40% | 60% | 80% | 100% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B: RGB + state + motion | 38.9 ± 1.0 | 40.8 | 35.5 | 36.9 | 36.4 | 36.9 | 43.2 | 42.3 |
| B with pose encoders pretrained on Gym99 | 38.4 ± 2.0 | 37.2 | 33.6 | 33.0 | 34.5 | 41.0 | 40.8 | 48.4 |
| RGB only (same fusion head) | 31.7 ± 0.7 | 29.6 | 25.3 | 29.1 | 30.1 | 33.7 | 40.1 | 33.9 |
| Pose only: state + motion (pretrained) | 35.9 ± 1.2 | 34.7 | 31.5 | 33.0 | 30.8 | 37.1 | 40.1 | 43.9 |
| Pose only: state + motion | 34.8 ± 1.4 | 39.9 | 35.2 | 34.0 | 32.0 | 32.3 | 34.4 | 35.7 |
| State stream only (first frame) | 30.5 ± 0.8 | 30.5 | 30.5 | 30.5 | 30.5 | 30.5 | 30.5 | 30.5 |
| Motion stream only | 29.1 ± 2.3 | 31.0 | 29.6 | 26.2 | 28.0 | 26.6 | 31.9 | 30.2 |

With the weaker frozen features pose adds 7.2 points to RGB. Pretraining the pose encoders raises pose-only B
from 34.8 to 35.9 (mostly at 60-100%), but not B with RGB. All runs: width 64, 120 epochs, class-weighted
loss, selection on val. At 10-20% observation part of every number comes from clip length (turn clips are longer).

Download [b_results.tar](https://cmu.box.com/s/wiqjxobaxat5tjki8u6eidwak7ych99r) (B and RGB-only runs with the fine-tuned
features: checkpoints, metrics, predictions; metrics, predictions and logits of all ablation runs, including the
pose-only runs `b_w64_s*` that the final fusion uses; pretrained encoders `runs/two_stream/pt_b_w64/pretrained.pt`) and [b_rgb_frozen.tar](https://cmu.box.com/s/wt801at9bu1ufj3siug7mll52ovoyngh)
(frozen RGB features), and extract them in the project root.

### Device, resuming
`--device auto` (default) uses the Apple GPU (MPS), then CUDA, then CPU. On macOS use a native arm64
Python (an Intel/Rosetta Python only gets torch 2.2.2, which cannot read the numpy-2 pickle) and set
`PYTORCH_ENABLE_MPS_FALLBACK=1`. Training writes `last.pt` every epoch: `--max-seconds N` stops after the epoch
that passes N seconds, and running the same command again resumes exactly (tested: identical losses).

## Task C: auxiliary supervision for the motion stream

Task C uses the same two-stream model, shared fine-tuned Gym99 RGB features, and randomly initialized pose encoders as the main Task B run. The motion stream also receives a six-class classification loss. The training loss is `fusion_loss + λ × motion_loss`. We selected `λ = 0.1` from `{0.1, 0.3, 1.0}` using seed 0 validation balanced accuracy, then trained with seeds 0, 1, and 2. Test results use the fusion head from each seed's best validation checkpoint.

### Results on Gym99

Values are test balanced accuracy (%), averaged over seven observation ratios and three seeds. The standard deviation is across seeds.

| Test subset | A | B | C | C − B (pp) |
| --- | ---: | ---: | ---: | ---: |
| All six classes | 46.45 ± 0.86 | 47.52 ± 1.03 | 47.45 ± 0.42 | −0.07 |
| Backward giant circle: half turn vs. no turn | 58.94 ± 3.81 | 60.68 ± 2.50 | 60.82 ± 4.68 | +0.14 |
| Forward giant circle: full turn vs. no turn | 46.78 ± 2.26 | 48.04 ± 4.63 | 45.28 ± 1.05 | −2.76 |

We selected one action pair per direction using mutual confusion in B's validation predictions at 10%, 20%, and 30% observation. On the test set, balanced accuracy for each pair is the mean recall of its two classes using the original six-class predictions.

C matched B overall and improved all-class balanced accuracy by 2.29 percentage points at 40% observation. At 10–30% observation, the backward pair was essentially unchanged and the forward pair scored lower with C. These results show no consistent early-recognition gain from the auxiliary loss on the selected pairs.

![A/B/C balanced accuracy across observation ratios for the selected Gym99 action pairs](results/task_c/hard_pairs.png)

[Full test results](results/task_c/test_balanced_accuracy.csv) · [Validation pair selection](results/task_c/validation_pairs.csv)

### Downloads

Download [c_results.tar](https://cmu.box.com/s/og68l6kvdi86rhmczhbes1u55aoiktfs) from CMU Box. It contains `best.pt`, `config.json`, and `predictions_test.csv` for seeds 0, 1, and 2. Extract it from the repository root:

```bash
tar -xf c_results.tar
```

The files will be placed in `runs/two_stream/c_finetuned_scratch_l01_s0/`, `s1/`, and `s2/` under the same naming pattern.

To regenerate the comparison figure, extract the A, B, and C result archives and run `python analyze_gym99_early.py` from the repository root.


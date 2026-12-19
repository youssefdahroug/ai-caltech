# 90.7% across 101 object categories, and the confidence was broken

Day 24 of my daily AI project challenge.

Caltech-101 has 101 object categories and about 60 photos per category. I split it 6,071 train
/ 1,303 validation / 1,303 test, stratified, seed 0, and made every configuration choice on
the validation split. The test split was scored once, after the configuration was locked.

Frozen ImageNet ResNet-18 features with a linear head reach **91.33% on validation** and
**90.71% on test**. The same features with a nearest-centroid classifier, no training at all,
reach **89.10%** on test.

The second half of the day is calibration: the model's confidence was badly wrong. Expected
calibration error on test was **0.1785** before, **0.0124** after one temperature parameter
fitted on validation, with accuracy unchanged.

## Results

| Model | Validation | Test |
|---|---|---|
| majority class | 9.21% | 9.21% |
| colour histogram (8 bins/channel) + logistic regression | 24.10% | 23.18% |
| 32x32 pixels + logistic regression | 41.29% | 40.91% |
| nearest centroid on frozen ImageNet features (no training) | - | 89.10% |
| **linear head on frozen ImageNet features** | **91.33%** | **90.71%** |
| same model + temperature scaling (T = 0.579) | - | 90.71%, ECE 0.0124 |

## Protocol, stated plainly

- Caltech-101 ships without a train/test split. I built one: per category, 70% train, 15%
  validation, 15% test, at seed 0. The split is saved in `splits.json` and reused by every stage.
- The head's epoch count (20 vs 40) and weight decay (1e-4 vs 5e-4) were chosen on the
  validation split only. Validation picked 20 epochs and 1e-4 (91.33%).
- The test split was scored once, after that choice, and reported as it came out (90.71%).
- The temperature was fitted on validation logits only; the test split was used once more to
  report ECE before and after. No other number in this README was selected on test.

## Setup, exactly as run

- Features: ResNet-18 with ImageNet weights, classifier replaced by `Identity`, inputs resized
  to 160x160 and normalised with ImageNet mean/std. Features are extracted once per split and
  cached in chunks, so the extraction can resume.
- Head: a single `nn.Linear(512, 101)`, AdamW lr 1e-3, weight decay 1e-4, 20 epochs, batch 64,
  label smoothing 0.1.
- Nearest centroid: class means of the training features, cosine similarity, no training.
- Calibration: temperature scaling with one scalar, fitted by LBFGS on the validation logits,
  ECE with 15 equal-width confidence bins.
- One CPU core, seed 0.

## What the experiment says

- **Almost all of the accuracy is the backbone, not the training.** A nearest-centroid
  classifier on the same frozen features gets 89.10%; the trained head adds 1.6 points. With
  60 photos per class, the ImageNet representation is doing the work.
- **Confidence is a separate bug from accuracy.** The model was 90.71% accurate and badly
  overconfident: in the 0.833-0.9 confidence bin it was right 99.3% of the time before
  scaling, and in the 0.3-0.367 bin it was right 77% of the time. One temperature brought ECE
  from 0.1785 to 0.0124 without touching accuracy. Anything downstream that uses the
  probability rather than the label benefits from that.
- **Pixels are not enough here.** 32x32 pixels with logistic regression gets 40.91%, a colour
  histogram 23.18%, the majority class 9.21%. The gap between 40.91% and 89.10% is what a
  pretrained representation buys.
- **Limits of this result.** Features are frozen, so this is not an upper bound for
  Caltech-101: fine-tuning the backbone would do better. The split is mine, not the
  dataset's, so the number is comparable within this repo, not to published leaderboards.

## Reproduce

```bash
pip install -r requirements.txt
python caltech.py split      # stratified 70/15/15, saved to splits.json
python caltech.py baselines  # majority, 32x32 pixels, and feature extraction (resumable)
python caltech.py head       # head epochs / weight decay grid, chosen on validation
python caltech.py test       # locked configuration scored once on test + calibration
python caltech.py extra      # colour histogram, nearest centroid, reliability curve data
python make_demo.py
```

One small AI project every day. Tomorrow: another one.

`#AI #MachineLearning #Python #100DaysOfCode #DataScience #ComputerVision`

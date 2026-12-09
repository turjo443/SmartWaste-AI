# SmartWaste AI — trained release
An Intelligent Waste Classification System Using Deep Learning

## Run the demo (no retraining required)
Use Python 3.10–3.12. Open a terminal in this folder:

```
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
Open http://localhost:8501. Upload an image or select a held-out example. The app loads models/best_model.pt. No remote API is required. Dependencies must be installed first. Browser UI was not tested in the build environment (Streamlit unavailable); actual checkpoint inference and Grad-CAM were tested.

## Actual experiment
User-provided TrashNet ZIP: all 2,527 JPEG files matched the extracted dataset byte-for-byte. Six conflicting-label exact duplicates excluded. 1,764 train, 378 validation, 379 test images. Seed 42; RGB 64x64, ImageNet normalization; training-only random horizontal flip; class-weighted cross entropy; AdamW (lr 0.001, weight decay 0.0001). Custom CNN: six epochs, batch 128; MobileNetV2: two epochs, batch 64, random initialization (no pretrained weights available). Unequal budgets make this an exploratory comparison, not a fair architecture ranking. Final checkpoints evaluated separately on validation/test. CNN selected by validation macro-F1, not test accuracy. CNN test accuracy 60.69%, macro-F1 57.31%; MobileNetV2 19.00%, macro-F1 5.32%. MobileNetV2 collapsed to one predicted class; do not claim transfer learning or high accuracy. No early stopping or validation learning curves in this run.

## Files
models/ contains both models and selected checkpoint. results/ contains actual dataset audit, split, curves, metrics, predictions, confusion matrices, Grad-CAM samples and experimental PDF. Source: core.py, data_utils.py, train.py, train_worker.py, evaluate_one.py, report.py, app.py. Dataset archive is included at data/dataset-resized.zip. Original source: https://github.com/garythung/trashnet.

## Reproduce training
```
python train.py --dataset-zip data/dataset-resized.zip --image-size 64 --batch-size 128 --cnn-epochs 6 --mobile-epochs 2
```
This convenient command uses a shared batch size; to reproduce the released experiment exactly, run train_worker.py separately with batch sizes 128 and 64 and evaluate_one.py using the supplied split CSV. See docs/TEST_STATUS.md. Higher accuracy is not guaranteed. Optional --pretrained-mobilenet downloads ImageNet weights if internet is available. The released weights are not pretrained.

## Limitations
Controlled backgrounds, small minority class, near duplicates may remain, no external field testing, short unequal training budgets, uncalibrated softmax scores, no guarantee of recyclability. See report for discussion.

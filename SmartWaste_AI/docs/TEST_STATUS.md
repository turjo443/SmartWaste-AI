# Verification and reproducibility
Real dataset: 2,527 JPEGs matched uploaded ZIP byte-for-byte. Both trained checkpoints and held-out test metrics are available. Selected checkpoint loaded and six held-out predictions and Grad-CAM overlays generated. Streamlit browser testing unavailable because package not installed. ImageNet weights unavailable; MobileNetV2 used random initialization. No synthetic results included.

Exact training commands (after extracting data/dataset-resized.zip into data/):

```
python train_worker.py --arch custom_cnn --data-root data/dataset-resized --split-csv results/dataset_split.csv --model-dir models --results-dir results --image-size 64 --batch-size 128 --epochs 6 --seed 42
python train_worker.py --arch mobilenet_v2 --data-root data/dataset-resized --split-csv results/dataset_split.csv --model-dir models --results-dir results --image-size 64 --batch-size 64 --epochs 2 --seed 42
python evaluate_one.py --arch custom_cnn --data-root data/dataset-resized --split-csv results/dataset_split.csv --model-path models/custom_cnn.pt --results-dir results --batch-size 128 --workers 0 --seed 42
python evaluate_one.py --arch mobilenet_v2 --data-root data/dataset-resized --split-csv results/dataset_split.csv --model-path models/mobilenet_v2.pt --results-dir results --batch-size 64 --workers 0 --seed 42
```

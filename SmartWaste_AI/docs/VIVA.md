# Viva and showcase notes

## Demo order
1. Introduce the problem: classifying household waste photos into six categories.
2. Open the original dataset page and dataset audit; explain published versus actual usable counts.
3. Show the notebook or training script, split CSV and augmentation.
4. Explain both architectures and their differences.
5. Show actual training curves, test comparison, confusion matrix and per-class report.
6. Show one correct and one incorrect held-out prediction if available. Explain Grad-CAM.
7. Run the app and upload a new photo. Explain limits and future work.

## Questions and answers
**Why deep learning?** Convolutional networks can learn spatial patterns such as texture, shape and edges directly from labeled images.

**Why this dataset?** TrashNet is a publicly available six-class waste image collection. We cite its original authors and record actual usable images after cleaning.

**What is preprocessing?** Decode RGB, resize to a fixed resolution, normalize pixel channels, remove exact duplicates; training-only augmentation adds controlled variability.

**Why stratified splitting?** To preserve class proportions approximately in training, validation and testing. It prevents minority classes from being omitted by chance. Exact duplicate removal happens first to reduce leakage.

**Why a CNN?** Convolution kernels learn local features, ReLU adds nonlinearity, pooling reduces spatial size, global average pooling summarizes features, and the final linear layer outputs six logits.

**What is MobileNetV2?** An efficient CNN architecture with inverted residual blocks and depthwise separable convolutions. Here we reuse ImageNet-pretrained features and train a new six-class head. The backbone is frozen.

**What is loss?** Class-weighted cross entropy measures how far logits are from the correct labels while giving minority training classes more influence.

**Why macro-F1?** It gives each class equal influence, so performance on the small trash class matters. Accuracy alone may hide weak minority-class recognition.

**How is the best model selected?** Choose its best epoch using validation macro-F1; choose the deployment architecture using the same metric. Test data only measure final performance.

**What is Grad-CAM?** It weights final convolutional feature maps using the gradient of a predicted class score and highlights positively contributing areas. It is not proof of correct causal reasoning.

**What is confidence?** The largest softmax score. It is not a calibrated probability that the model is correct.

**What is your contribution?** A common-split comparison, exact duplicate-aware preprocessing, class-weighted training, macro-F1 evaluation, Grad-CAM and a checkpoint-driven demo. This is not a new architecture claim.

**What limitations exist?** Controlled photo backgrounds, class imbalance, near duplicates, unfamiliar objects, mixed waste and no external field validation. Recycling rules differ by location.

**What accuracy did you get?** Read the actual `results/model_comparison.csv` after training. Report the measured values and which split they came from. Do not invent an accuracy or quote another author's score as your own.

**What if training fails?** Be transparent: show the implementation and describe the blocker. Do not present the synthetic smoke test as real data evidence.

## Actual release correction (takes precedence over earlier proposed plan)
Both models were initialized randomly. CNN trained 6 epochs, MobileNetV2 2 epochs, 64x64 images, horizontal flip only. Test accuracies 60.69% and 19.00%; selected CNN by validation macro-F1. No early stopping. Unequal training budgets limit the comparison. Do not claim transfer learning or validation curves.

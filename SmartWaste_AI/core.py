"""Model architectures, image preprocessing and genuine model inference."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image, ImageOps

CLASSES = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
SIZE = 160
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
ARCHITECTURES = ('custom_cnn', 'mobilenet_v2')
GUIDANCE = {
    'cardboard': 'Keep dry and flatten. Use a paper/cardboard collection point if locally accepted.',
    'glass': 'Separate glass carefully. Check whether the local collector accepts this type of glass.',
    'metal': 'Separate clean metal packaging. Do not handle sharp metal without protection.',
    'paper': 'Keep paper dry and separate from food-contaminated materials.',
    'plastic': 'Check the resin type and local recycling rules. Not every plastic is recyclable.',
    'trash': 'Check local residual-waste instructions; do not mix batteries, chemicals or sharps with household waste.',
}

def transform(train=False, size=SIZE):
    steps = [transforms.Resize((size,size))]
    if train:
        steps += [transforms.RandomHorizontalFlip(), transforms.RandomRotation(12),
                  transforms.ColorJitter(brightness=.15, contrast=.15, saturation=.12)]
    return transforms.Compose(steps + [transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

class CustomCNN(nn.Module):
    def __init__(self, n=6):
        super().__init__()
        blocks = []
        for a,b in [(3,24),(24,48),(48,96),(96,128)]:
            blocks += [nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU(),nn.MaxPool2d(2)]
        self.features = nn.Sequential(*blocks)
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d((1,1)),nn.Flatten(),nn.Dropout(.3),nn.Linear(128,n))
    def forward(self, x):
        return self.classifier(self.features(x))

def build_model(arch, pretrained=False):
    if arch == 'custom_cnn':
        return CustomCNN(len(CLASSES))
    if arch == 'mobilenet_v2':
        m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT if pretrained else None)
        m.classifier[1] = nn.Linear(m.last_channel,len(CLASSES))
        return m
    raise ValueError(f'Unknown architecture: {arch}')

def freeze_backbone(model, arch):
    if arch == 'mobilenet_v2':
        for p in model.features.parameters(): p.requires_grad = False

def load_checkpoint(path, device='cpu'):
    payload = torch.load(Path(path), map_location=device, weights_only=True)
    if payload.get('classes') != CLASSES:
        raise ValueError('Checkpoint class mapping does not match SmartWaste AI.')
    model = build_model(payload['architecture'], pretrained=False)
    model.load_state_dict(payload['state_dict'])
    return model.to(device).eval(), payload

def prepare_image(image):
    return ImageOps.exif_transpose(image).convert('RGB')

def classify(model, image, size=SIZE, device='cpu'):
    img = prepare_image(image)
    with torch.inference_mode():
        probs = model(transform(size=size)(img).unsqueeze(0).to(device)).softmax(1)[0].cpu().numpy()
    return probs

def gradcam(model, image, arch, size=SIZE, device='cpu'):
    """Class-specific CAM over the last convolutional feature map; no saliency fabrication."""
    img = prepare_image(image).resize((size,size))
    x = transform(size=size)(img).unsqueeze(0).to(device).requires_grad_(True)
    acts = []
    target = model.features[-2] if arch == 'custom_cnn' else model.features[-1]
    handle = target.register_forward_hook(lambda module, inp, out: acts.append(out))
    try:
        model.eval()
        with torch.enable_grad():
            logits = model(x)
            k = int(logits.argmax(1).item())
            a = acts[0]
            grad = torch.autograd.grad(logits[0,k], a)[0]
            cam = (grad.mean((2,3),keepdim=True) * a).sum(1)[0].relu().detach().cpu().numpy()
        peak = float(cam.max())
        if peak <= 1e-12:
            return img, False
        cam = np.clip(cam / peak,0,1)
        heat = Image.fromarray(np.uint8(cam*255)).resize(img.size,Image.Resampling.BILINEAR)
        h = np.asarray(heat,dtype=np.float32)/255
        import matplotlib
        color = matplotlib.colormaps['jet'](h)[...,:3] * 255
        strength = .5*h[...,None]
        blended = np.asarray(img,dtype=np.float32)*(1-strength) + color*strength
        return Image.fromarray(np.uint8(np.clip(blended,0,255))), True
    finally:
        handle.remove()

"""Optional Gradio demo for Colab. Public tunnel requires explicit user opt-in."""
import json
from pathlib import Path
import numpy as np
import gradio as gr
from core import CLASSES, GUIDANCE, load_checkpoint, classify, gradcam
BASE=Path(__file__).resolve().parent

def build_demo():
    summary=json.loads((BASE/'results'/'summary.json').read_text())
    if summary.get('run_type')!='real_dataset_training': raise RuntimeError('A completed real training run is required.')
    model,payload=load_checkpoint(BASE/'models'/'best_model.pt')
    if payload['architecture']!=summary['selected_model']: raise RuntimeError('Checkpoint and summary mismatch.')
    def predict(image):
        if image is None: raise gr.Error('Please choose a waste image first.')
        probs=classify(model,image,payload['image_size']); k=int(np.argmax(probs)); c=CLASSES[k]
        overlay,ok=gradcam(model,image,payload['architecture'],payload['image_size'])
        note=f'**{c.title()}** | Softmax score: {probs[k]:.1%}\n\n{GUIDANCE[c]}\n\n'
        if probs[k]<.60: note+='Low score: confirm manually.\n\n'
        if not ok: note+='No positive Grad-CAM activation found.\n\n'
        note+='Scores are not calibrated probabilities. Check local recycling rules.'
        return {label:float(p) for label,p in zip(CLASSES,probs)},overlay,note
    with gr.Blocks(title='SmartWaste AI') as demo:
        gr.Markdown('# SmartWaste AI\n### Waste image classification · CNN + MobileNetV2\nUpload one clear image to classify it using your trained checkpoint.')
        with gr.Row():
            with gr.Column():
                image=gr.Image(type='pil',label='Waste photograph'); button=gr.Button('Classify waste',variant='primary')
                examples=[[str(BASE/'results'/'sample_images'/f'{c}.jpg')] for c in CLASSES if (BASE/'results'/'sample_images'/f'{c}.jpg').exists()]
                if examples: gr.Examples(examples,inputs=image,label='Held-out test images')
            with gr.Column():
                scores=gr.Label(num_top_classes=6,label='Model scores'); cam=gr.Image(label='Grad-CAM explanation'); advice=gr.Markdown()
        button.click(predict,inputs=image,outputs=[scores,cam,advice]); gr.Markdown('Educational prototype. Public demo links should only be used with non-sensitive images.')
    return demo

if __name__=='__main__': build_demo().launch()

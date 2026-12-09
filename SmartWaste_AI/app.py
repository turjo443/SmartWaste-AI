"""Run with: python -m streamlit run app.py"""
from pathlib import Path
import json, io
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError
from core import CLASSES, GUIDANCE, load_checkpoint, classify, gradcam, prepare_image

BASE=Path(__file__).resolve().parent
st.set_page_config(page_title='SmartWaste AI',page_icon='♻️',layout='wide')
st.markdown('''<style>
.block-container{max-width:1120px;padding-top:2rem;padding-bottom:3rem}
[data-testid="stMetric"]{border:1px solid #bed5cc;border-radius:12px;padding:14px;}
.eyebrow{font-size:.76rem;font-weight:700;letter-spacing:.14em;color:#26816a;text-transform:uppercase}
.hero{border-left:5px solid #26816a;padding:0 0 0 18px;margin:12px 0 26px}
.hero h1{margin:0;font-size:clamp(1.8rem,5vw,2.9rem);line-height:1.16}
.hero p{margin:.6rem 0 0;opacity:.82;font-size:1rem;line-height:1.5}
</style>''',unsafe_allow_html=True)
st.markdown('<div class="eyebrow">Computer vision / Deep learning lab</div><div class="hero"><h1>SmartWaste AI</h1><p>Identify waste materials and understand model predictions with explainable AI.</p></div>',unsafe_allow_html=True)
summary_file=BASE/'results'/'summary.json'; checkpoint=BASE/'models'/'best_model.pt'
summary=json.loads(summary_file.read_text()) if summary_file.exists() else None
ready=bool(summary and summary.get('run_type')=='real_dataset_training' and checkpoint.is_file())
@st.cache_resource
def get_model(path,modified): return load_checkpoint(path)

with st.sidebar:
    st.header('Project information')
    st.caption('TrashNet • 6 classes • CNN + MobileNetV2')
    st.write('Model status: '+('Trained checkpoint available' if ready else 'Training required'))
    st.write('Model selection uses validation macro-F1. Test data are held out.')
    st.divider(); st.caption('Educational prototype. Do not use as a guarantee of recycling eligibility.')

tab1,tab2,tab3=st.tabs(['Classify image','Experimental results','About the project'])
with tab1:
    if not ready:
        st.warning('No completed real-dataset training run found. Train the models first. This app does not display mock predictions.')
        st.code('python train.py\npython -m streamlit run app.py',language='bash')
    else:
        model,payload=get_model(str(checkpoint),checkpoint.stat().st_mtime_ns)
        if payload['architecture']!=summary['selected_model']:
            st.error('Checkpoint and experimental summary mismatch. Re-run training.'); st.stop()
        st.caption('Active model: '+payload['architecture'].replace('_',' ').title())
        left,right=st.columns([1,1],gap='large')
        with left:
            st.subheader('1. Choose an image')
            source=st.radio('Image source',['Upload a photo','Held-out test example'],horizontal=True)
            image=None
            if source=='Upload a photo':
                f=st.file_uploader('Upload a clear photo of one waste item',type=['jpg','jpeg','png','webp'])
                if f is not None:
                    try:
                        if f.size>12*1024*1024: raise ValueError('Please choose an image smaller than 12 MB.')
                        with Image.open(io.BytesIO(f.getvalue())) as im:
                            if im.width*im.height>25_000_000: raise ValueError('Image resolution is too large.')
                            image=prepare_image(im)
                    except (UnidentifiedImageError,OSError,ValueError,Image.DecompressionBombError) as e: st.error(f'Could not open image: {e}')
            else:
                sample=st.selectbox('Known test label',CLASSES)
                path=BASE/'results'/'sample_images'/f'{sample}.jpg'
                if path.exists():
                    with Image.open(path) as im: image=prepare_image(im)
                else: st.info('Sample not available. Upload a photo instead.')
            if image is not None: st.image(image,caption='Input image',use_container_width=True)
        with right:
            st.subheader('2. Model prediction')
            if image is None: st.info('Choose an image to see a prediction and the confidence scores.')
            else:
                probs=classify(model,image,payload['image_size']); k=int(np.argmax(probs)); label=CLASSES[k]
                a,b=st.columns(2); a.metric('Predicted class',label.title()); b.metric('Softmax score',f'{probs[k]:.1%}')
                if probs[k]<.60: st.warning('Low model confidence. Confirm the material manually.')
                st.caption('Softmax scores are not calibrated probabilities of correctness.')
                for i in np.argsort(probs)[::-1]:
                    st.write(f'{CLASSES[i].title()} — {probs[i]:.1%}'); st.progress(float(probs[i]))
                st.markdown('**Suggested handling**'); st.write(GUIDANCE[label]); st.caption('Check local collection and recycling rules.')
        if image is not None:
            st.divider(); st.subheader('3. Explain the prediction')
            cam,ok=gradcam(model,image,payload['architecture'],payload['image_size'])
            c,d=st.columns(2); c.image(cam,caption='Grad-CAM: warmer colors indicate stronger positive contribution',use_container_width=True)
            d.write('Grad-CAM highlights regions that contributed to the predicted class. It does not establish causal reasoning or correct identification.')
            if not ok: d.warning('No positive activation was found for this image.')
with tab2:
    st.subheader('Model comparison and evaluation')
    if not ready: st.info('Metrics and plots will be populated only after real training completes.')
    else:
        df=pd.DataFrame(summary['metrics']).T; st.dataframe(df[['accuracy','precision_macro','recall_macro','f1_macro','validation_f1_macro','best_epoch']].round(4),use_container_width=True)
        st.caption('Metrics are from the held-out test set except validation F1 and final checkpoint epoch.')
        for name in ['class_distribution','model_comparison','custom_cnn_learning_curves','mobilenet_v2_learning_curves','custom_cnn_confusion_matrix','mobilenet_v2_confusion_matrix','sample_predictions_gradcam']:
            f=BASE/'results'/f'{name}.png'
            if f.exists(): st.image(str(f),use_container_width=True)
        report=BASE/'results'/'project_report.pdf'
        if report.exists(): st.download_button('Download experimental report (PDF)',report.read_bytes(),file_name='SmartWaste_AI_Report.pdf',mime='application/pdf')
with tab3:
    st.subheader('Problem, method and contribution')
    st.write('Classify cardboard, glass, metal, paper, plastic and residual trash using a common image dataset. Compare a small CNN trained from scratch with a MobileNetV2 model (random initialization in this run), and visualize predictions using Grad-CAM.')
    st.markdown('**Workflow:** data acquisition → RGB preprocessing → exact duplicate removal → stratified split → model training → validation selection → held-out evaluation → web demo.')
    st.markdown('**Limitations:** single-object images, simple backgrounds, class imbalance, no external field validation, uncalibrated confidence.')
    st.markdown('[Original TrashNet dataset](https://github.com/garythung/trashnet)')

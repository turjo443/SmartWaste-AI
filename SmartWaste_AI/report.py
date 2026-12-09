"""Generate a report exclusively from the completed training run."""
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
from xml.sax.saxutils import escape
import pandas as pd

NAMES={'custom_cnn':'Custom CNN','mobilenet_v2':'MobileNetV2'}

def generate_report(base,summary):
    base=Path(base); results=base/'results'; audit=summary['dataset_audit']; ms=summary['metrics']; selected=summary['selected_model']; smoke=summary['run_type']!='real_dataset_training'
    title='SYNTHETIC SMOKE TEST - NOT EXPERIMENTAL EVIDENCE' if smoke else 'SmartWaste AI'
    styles=getSampleStyleSheet(); styles.add(ParagraphStyle(name='Lead',fontName='Helvetica',fontSize=11,leading=16,spaceAfter=10,textColor=colors.HexColor('#243a32')))
    styles['Heading1'].textColor=colors.HexColor('#17654f'); styles['Heading2'].textColor=colors.HexColor('#17654f'); styles['BodyText'].leading=14; styles['BodyText'].spaceAfter=7
    story=[]
    def p(s,style='BodyText'): story.append(Paragraph(s,styles[style]))
    def h(s): p(s,'Heading2')
    def chart(name,width=475):
        path=results/name
        from PIL import Image as PI
        with PI.open(path) as i: height=width*i.height/i.width
        story.append(Image(str(path),width=width,height=height)); story.append(Spacer(1,7))
    def tab(rows,widths=None):
        t=Table(rows,colWidths=widths,repeatRows=1,hAlign='LEFT'); t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#17654f')),('TEXTCOLOR',(0,0),(-1,0),colors.white),('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('FONTNAME',(0,1),(-1,-1),'Helvetica'),('FONTSIZE',(0,0),(-1,-1),9),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('BOTTOMPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),7),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#eff6f3'),colors.white]),('LINEBELOW',(0,-1),(-1,-1),.5,colors.HexColor('#c8d9d2'))])); story.append(t); story.append(Spacer(1,9))
    p(title,'Title'); p('An Intelligent Waste Classification System Using Deep Learning','Lead'); p('ML and Data Driven Analysis | Experimental project report')
    h('1. Problem statement and objective'); p('Manual sorting of household waste can be inconsistent. This project studies six-category image classification as a decision-support tool, not an automated guarantee of recyclability. The objective is to compare a lightweight CNN with MobileNetV2 and explain selected predictions using Grad-CAM.')
    h('2. Dataset and preprocessing'); p(f"Published source: TrashNet by Gary Thung and Mindy Yang (Stanford CS229, 2016), 2,527 photographs across six categories. Actual usable images in this run: {audit['usable_images']}. Corrupt images excluded: {audit['excluded_corrupt']}. Exact duplicate copies excluded: {audit['excluded_same_label_duplicates']}; cross-label duplicates excluded: {audit['excluded_cross_label_duplicates']}.")
    p(f"The pipeline decodes RGB images, checks exact pixel hashes, removes duplicates before splitting, and creates a reproducible stratified 70/15/15 split (seed {summary['seed']}). Images are resized to {summary['image_size']} x {summary['image_size']} and ImageNet-normalized. Only training data receive random horizontal flips.")
    d=pd.read_csv(results/'class_distribution.csv'); tab([['Class','Train','Validation','Test']]+[[str(r['class']),str(r.train),str(r.validation),str(r.test)] for _,r in d.iterrows()], [170,100,100,100]);
    h('3. Experimental design')
    mobile_method = ('MobileNetV2 uses an ImageNet-pretrained frozen feature extractor and a new six-class classifier.' if summary.get('mobilenet_pretrained', False) else 'MobileNetV2 is trained end-to-end from random initialization because pretrained ImageNet weights were unavailable in the offline training environment.')
    p('Custom CNN learns convolutional features from scratch using four convolution, batch normalization, ReLU and pooling blocks. ' + mobile_method + ' Both use the same split, class-weighted cross entropy and AdamW. CPU constraints led to unequal training budgets (six CNN epochs, batch size 128; two MobileNetV2 epochs, batch size 64); this is an exploratory comparison, not a controlled architecture ranking. The validation and test partitions are evaluated separately from one combined inference pass; validation macro-F1 selects the architecture, while test results remain held out.')
    if smoke: p('TEST FIXTURE ONLY: MobileNetV2 is untrained at initialization; this run must never be presented as real TrashNet results.')
    story.append(PageBreak()); h('4. Dataset analysis and test results'); chart('class_distribution.png',430)
    tab([['Model','Val macro-F1','Test accuracy','Test precision*','Test recall*','Test F1*']]+[[NAMES[k],f"{v['validation_f1_macro']:.3f}",f"{v['accuracy']:.3f}",f"{v['precision_macro']:.3f}",f"{v['recall_macro']:.3f}",f"{v['f1_macro']:.3f}"] for k,v in ms.items()],[110,72,72,72,72,72]); p('*Macro-averaged over the six classes. Macro-F1 gives minority classes equal importance. All scores shown above are computed by the training script.')
    p(f"Selected model: {NAMES[selected]}, based on validation macro-F1 of {ms[selected]['validation_f1_macro']:.3f} after {ms[selected]['epochs_run']} training epochs. Test results were not used to select the model.")
    chart('model_comparison.png',445)
    story.append(PageBreak()); h('5. Learning curves and model behavior')
    for k in ms:
        p(NAMES[k] + f" | {ms[k]['epochs_run']} epochs run; final checkpoint epoch {ms[k]['best_epoch']}."); chart(k+'_learning_curves.png',475)
    p('The curves show training accuracy and training loss over the configured epochs. Final validation metrics are reported separately for architecture selection. Because the validation set is not repeatedly evaluated during fitting, the training curves should not be described as validation curves.')
    story.append(PageBreak()); h('6. Confusion matrices and error analysis')
    for k in ms:
        cm=pd.read_csv(results/f'{k}_confusion_matrix.csv',index_col=0); a=cm.values.copy(); import numpy as np; np.fill_diagonal(a,0); i,j=np.unravel_index(a.argmax(),a.shape)
        p(NAMES[k] + (f': most frequent off-diagonal error: {escape(str(cm.index[i]))} predicted as {escape(str(cm.columns[j]))} ({int(a[i,j])} cases).' if a[i,j] else ': no off-diagonal errors in this test run.'))
        chart(k+'_confusion_matrix.png',315)
    story.append(PageBreak()); h('7. Sample predictions and explainability'); chart('sample_predictions_gradcam.png',475); p('Grad-CAM uses gradients of the predicted class score at the final convolutional feature map to visualize positively contributing regions. This is an interpretability aid, not proof that the model reasons like a human. Examples are taken from the held-out set, one per class.')
    h('8. Functional application'); p('The optional Streamlit interface loads the selected saved checkpoint, applies identical preprocessing, predicts the most probable class, displays all six softmax scores, and computes Grad-CAM. A low confidence indicator is a heuristic, not a calibrated out-of-distribution detector. Recycling advice depends on local policy.')
    h('9. Limitations and future work'); p('TrashNet photographs often show single objects against simple backgrounds. The model may struggle with mixed waste, dirty objects, shadows and unfamiliar classes. Exact deduplication does not remove all near duplicates or guarantee object-level independence. The trash class is smaller than other classes. No external Bangladesh-specific validation, calibrated confidence, or production deployment is established. Future work should collect independent field images, validate near-duplicate grouping, calibrate confidence and test real recycling contexts.')
    h('10. References'); p('Thung, G. and Yang, M. (2016). Classification of Trash for Recyclability Status. Stanford CS229. Dataset: https://github.com/garythung/trashnet.'); p('Sandler et al. (2018). MobileNetV2: Inverted Residuals and Linear Bottlenecks. CVPR.'); p('Selvaraju et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. ICCV.')
    def footer(canvas,doc):
        canvas.setFont('Helvetica',9); canvas.setFillColor(colors.HexColor('#52645c')); canvas.drawRightString(A4[0]-44,25,str(doc.page))
    doc=SimpleDocTemplate(str(results/'project_report.pdf'),pagesize=A4,leftMargin=44,rightMargin=44,topMargin=40,bottomMargin=40,title=title,author='SmartWaste AI project'); doc.build(story,onFirstPage=footer,onLaterPages=footer)

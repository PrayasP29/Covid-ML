"""CT Research Lab: presentation layer for the original exported classifier."""
from pathlib import Path
import hashlib
import html
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from src.gradcam import create_overlay, heatmap_rgb
from src.image_input import read_image
from src.inference import InferenceEngine
from src.model_loader import load_config

APP_DIR = Path(__file__).resolve().parent
ASSETS = APP_DIR / 'assets'
st.set_page_config(
    page_title='CT Research Lab',
    page_icon=str(ASSETS / 'lab_icon.png'),
    layout='wide',
    initial_sidebar_state='expanded',
)
# CSS is local and static. Escape all dynamic text used in HTML below.
st.markdown('<style>' + (APP_DIR / 'theme.css').read_text(encoding='utf-8') + '</style>', unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def get_engine():
    return InferenceEngine(device='cpu')


def chart(name, caption):
    # Preserve the original notebook figures, including their colors and scales.
    st.image(str(ASSETS / (name + '.png')), caption=caption, width='stretch')


def section(number, title, description=''):
    st.markdown(
        f'<div class="lab-section"><span>{html.escape(number)}</span>'
        f'<h2>{html.escape(title)}</h2></div>'
        + (f'<p class="lab-section-note">{html.escape(description)}</p>' if description else ''),
        unsafe_allow_html=True,
    )


def method_card(title, body):
    st.markdown(
        f'<div class="lab-method"><h3>{html.escape(title)}</h3>'
        f'<p>{html.escape(body)}</p></div>', unsafe_allow_html=True,
    )


def empty_preview():
    st.markdown('''<div class="lab-empty">
      <svg viewBox="0 0 72 72" fill="none" aria-hidden="true">
        <rect x="8" y="8" width="56" height="56" rx="5" stroke="#7d87d0" stroke-width="1.5"/>
        <circle cx="36" cy="36" r="19" stroke="#b9c1ff" stroke-width="1.5"/>
        <path d="M36 19v34M19 36h34" stroke="#b9c1ff" stroke-width="1" stroke-dasharray="3 4"/>
        <path d="M8 20V8h12M52 8h12v12M64 52v12H52M20 64H8V52" stroke="#fff" stroke-width="2"/>
      </svg>
      <div class="lab-empty-title">Awaiting an image</div>
      <p>Upload a de-identified CT slice to preview the model input and begin the analysis. Only use research images similar to the training data.</p>
    </div>''', unsafe_allow_html=True)


with st.sidebar:
    st.markdown('''<div class="lab-brand">
      <div class="lab-mark" aria-hidden="true">CT</div>
      <div class="lab-brand-name">CT Research Lab</div>
      <div class="lab-brand-note">COMPUTER VISION / EXPLAINABLE AI</div>
    </div><div class="lab-side-label">Workspace</div>''', unsafe_allow_html=True)
    page = st.radio('Workspace', ['Image analysis', 'Model performance', 'Methodology'], label_visibility='collapsed')
    st.divider()
    st.markdown('<div class="lab-side-label">Inference engine</div>', unsafe_allow_html=True)
    st.markdown('**MobileNetV3-Large**')
    st.caption('PyTorch / CPU inference\n\nFine-tuned model · 4.2M parameters')
    st.divider()
    st.markdown('**Research use only**')
    st.caption('Not for diagnosis, screening or treatment. Use de-identified research images only. DICOM is not supported.')
    if page == 'Image analysis' and st.button('Clear analysis', width='stretch'):
        st.session_state.pop('analysis', None)
        st.session_state['upload_version'] = st.session_state.get('upload_version', 0) + 1
        st.rerun()

try:
    config = load_config()
except (OSError, ValueError, KeyError) as exc:
    st.error(f'Model files could not be read: {exc}')
    st.stop()

page_details = {
    'Image analysis': ('01 / Inference workspace', 'CT scan classification',
                       'Inspect the model’s class scores and the spatial features associated with its predictions.'),
    'Model performance': ('02 / Evaluation workspace', 'Model performance',
                          'Explore held-out image-level results, comparative experiments and computational efficiency.'),
    'Methodology': ('03 / Research documentation', 'Methodology & model card',
                    'Understand the dataset, model architecture, inference pipeline and experimental limitations.'),
}
kicker, title, description = page_details[page]
st.markdown(f'''<div class="lab-hero">
    <div class="lab-kicker">{html.escape(kicker)}</div>
    <h1>{html.escape(title)}</h1>
    <p>{html.escape(description)}</p>
    <div class="lab-pills"><span class="lab-pill lab-pill--active">MobileNetV3-Large</span>
      <span class="lab-pill">Binary classification</span><span class="lab-pill">Grad-CAM</span></div>
  </div>''', unsafe_allow_html=True)
st.markdown('''<div class="lab-notice" role="note"><strong>Educational research only.</strong>
  Outputs are not clinical diagnoses or calibrated probabilities. Do not upload identifiable patient data.</div>''', unsafe_allow_html=True)

if page == 'Image analysis':
    section('01', 'Image input', 'Select a research image and choose the class to explain.')
    left, right = st.columns([1, 1.35], gap='large')
    with left:
        uploaded = st.file_uploader(
            'Upload CT image', type=['png', 'jpg', 'jpeg'],
            key=f"upload_{st.session_state.get('upload_version', 0)}",
            help='Single-frame PNG/JPEG, up to 10 MiB and 16 megapixels.',
        )
        target_name = st.selectbox('Grad-CAM target class', ['Predicted class', 'Non-COVID-19', 'COVID-19'])
        target_class = {'Predicted class': None, 'Non-COVID-19': 0, 'COVID-19': 1}[target_name]
        opacity = st.slider('Overlay opacity', 0.0, 1.0, 0.4, 0.05)
        st.caption('Adjusts the visualization without running inference again.')
        run = st.button('Run analysis', type='primary', disabled=uploaded is None, width='stretch')
    image = None
    if uploaded is not None:
        data = uploaded.getvalue()
        key = (hashlib.sha256(data).hexdigest(), target_class)
        if st.session_state.get('analysis', {}).get('key') != key:
            st.session_state.pop('analysis', None)
        try:
            image = read_image(data)
        except (ValueError, OSError) as exc:
            st.error(str(exc))
        if run and image is not None:
            try:
                with st.spinner('Running CPU inference and Grad-CAM...'):
                    engine = get_engine()
                    start = time.perf_counter()
                    result, cam = engine.analyze(image, target_class=target_class)
                    st.session_state['analysis'] = {
                        'key': key, 'result': result, 'cam': cam,
                        'elapsed': time.perf_counter() - start,
                    }
            except (OSError, ValueError, RuntimeError) as exc:
                st.session_state.pop('analysis', None)
                st.error(f'Inference failed: {exc}')
    else:
        st.session_state.pop('analysis', None)
    with right:
        st.markdown('<div class="lab-preview-label">Image preview</div>', unsafe_allow_html=True)
        if image is not None:
            preview = image.copy()
            preview.thumbnail((720, 410))
            st.image(preview, caption='Original uploaded image')
        else:
            empty_preview()
        st.caption('The model does not verify that the input is a lung CT. This application does not write uploads to disk.')

    analysis = st.session_state.get('analysis')
    if analysis and image is not None:
        result, cam = analysis['result'], analysis['cam']
        st.divider()
        section('02', 'Classification result', 'Predicted dataset label and uncalibrated model scores.')
        st.markdown(f'''<div class="lab-prediction"><div class="lab-prediction-label">Predicted dataset class</div>
          <div class="lab-prediction-value">{html.escape(result['prediction'])}</div></div>''', unsafe_allow_html=True)
        a, b, c = st.columns(3)
        a.metric('Non-COVID-19 score', f"{100 * result['non_covid_probability']:.4f}%")
        b.metric('COVID-19 score', f"{100 * result['covid_probability']:.4f}%")
        c.metric('Compute time', f"{analysis['elapsed'] * 1000:.0f} ms")
        st.caption('Scores are softmax outputs, not calibrated clinical risks; high scores can be wrong. Compute time includes Grad-CAM, but excludes model loading and browser transfer.')
        st.divider()
        section('03', 'Model explainability', 'Inspect the original model input, activation map and their overlay.')
        st.caption(f"Target: {result['gradcam_target']} / Final convolutional block / 7 × 7 source map")
        a, b, c = st.columns(3, gap='medium')
        model_view = image.resize((224, 224), resample=Image.Resampling.BILINEAR)
        a.image(model_view, caption='01 / Model input · RGB, 224 × 224', width='stretch')
        b.image(heatmap_rgb(cam), caption='02 / Class-specific Grad-CAM', width='stretch')
        overlay = (create_overlay(image, cam, opacity) * 255).round().astype(np.uint8)
        c.image(overlay, caption='03 / Interactive overlay', width='stretch')
        st.markdown('''<div class="lab-legend"><span>Low / zero</span><span class="lab-legend-bar" aria-hidden="true"></span>
          <span>Higher relative positive contribution</span></div>''', unsafe_allow_html=True)
        if float(cam.max()) == 0.0:
            st.info('No positive activation was found for this class at the selected layer.')
        st.caption('Each map is normalized separately. Heatmaps indicate relative model contributions, not infection localization, severity or segmentation.')
    else:
        st.caption('Classification scores and activation maps will appear after analysis.')

elif page == 'Model performance':
    section('01', 'Evaluation overview', 'Historical results from the original held-out image-level test split.')
    metrics = config['test_metrics']
    a, b, c, d = st.columns(4)
    a.metric('Accuracy', f"{metrics['accuracy']:.2f}%")
    b.metric('Balanced accuracy', f"{metrics['balanced_accuracy']:.2f}%")
    c.metric('ROC-AUC', f"{metrics['roc_auc']:.4f}")
    d.metric('Test images', f"{config['test_samples']:,}")
    st.caption('These are recorded notebook results, not a new evaluation in this application. Patient-level independence is unverified.')
    df = pd.read_csv(ASSETS / 'model_comparison.csv', index_col='Model')
    section('02', 'Experiment results', 'Compare classification quality and efficiency across the three original models.')
    tabs = st.tabs(['Evaluation', 'Model comparison', 'Efficiency'])
    with tabs[0]:
        a, b, c = st.columns(3)
        a.metric('Correct predictions', '1,257')
        b.metric('Incorrect predictions', '9')
        c.metric('F1-score', f"{metrics['f1_score']:.2f}%")
        st.markdown('**Confusion matrix and ROC curve**')
        a, b = st.columns(2)
        with a:
            chart('confusion_matrix', 'Actual rows / predicted columns; 142 Non-COVID and 1,124 COVID images.')
        with b:
            chart('roc', 'ROC curve from notebook 08.')
        st.markdown('**Classification metrics and precision–recall**')
        a, b = st.columns(2)
        with a:
            chart('test_metrics', 'Classification metrics (%)')
        with b:
            chart('precision_recall', 'COVID-positive precision–recall curve')
    with tabs[1]:
        st.dataframe(df[['Accuracy', 'Balanced Accuracy', 'Sensitivity', 'Specificity', 'Macro F1', 'ROC-AUC', 'Incorrect Predictions', 'Non-COVID AP']].round(4), width='stretch')
        chart('comparison_metrics', 'Historical evaluation on the same test split.')
        chart('comparison_confusion', 'All three confusion matrices.')
        chart('comparison_roc', 'ROC comparison.')
        st.caption('Training budgets differ. Baseline CNN has slightly higher sensitivity; fine-tuned MobileNetV3 has higher balanced accuracy.')
    with tabs[2]:
        st.dataframe(df[['Total Parameters', 'Model State Size (MiB)', 'Inference Latency (ms)']].round(4), width='stretch')
        chart('comparison_efficiency', 'Parameter count, tensor storage and measured inference latency.')
        st.caption('Historical latency from notebook 09 is hardware-specific and excludes preprocessing and Grad-CAM. Only the fine-tuned model is bundled for live inference.')
    st.download_button('Download comparison data (CSV)', (ASSETS / 'model_comparison.csv').read_bytes(), 'model_comparison.csv', 'text/csv')

else:
    section('01', 'Experiment overview', 'The original training pipeline and exported model specifications.')
    a, b, c = st.columns(3)
    a.metric('Dataset images', f"{config['dataset_size']:,}")
    b.metric('Parameters', '4,204,594')
    c.metric('Best epoch', str(config['best_epoch']))
    section('02', 'Model and inference pipeline')
    a, b = st.columns(2)
    with a:
        method_card('Dataset and split', 'Binary classification of dataset labels. The original dataset contains 7,495 COVID-19 and 944 Non-COVID-19 images. The exploratory stratified split is image-level (70/15/15).')
        method_card('Architecture and preprocessing', 'RGB conversion, resize to 224 × 224 and ImageNet normalization. MobileNetV3-Large uses a two-class classification head, followed by softmax. Class 0 is Non-COVID-19; class 1 is COVID-19.')
    with b:
        method_card('Training strategy', 'Experiments compare a custom CNN, frozen MobileNetV3-Large and fine-tuned MobileNetV3-Large. The application loads the exported weights; no training or weight updates occur.')
        method_card('Explainable AI', 'Grad-CAM captures the final convolutional activations and selected-class logit gradients, computes channel importance, combines activations, applies ReLU, resizes and normalizes. This follows the original notebook 10 implementation.')
    section('03', 'Limitations and intended use')
    for limitation in config['limitations']:
        st.markdown(f'- {limitation}')
    st.markdown('''- Grad-CAM highlighted non-lung and peripheral regions in some samples; shortcut learning is a concern, not a proven mechanism.
- This model cannot detect out-of-distribution images or assess image quality. It is not a CT scan validator.
- The original test metrics cannot establish patient-level or clinical performance.

**Intended use:** educational demonstration of a machine learning workflow, not medical decision-making.''')
    with st.expander('View original export metadata'):
        st.json(config)

st.divider()
st.markdown('''<div class="lab-footer"><span>CT Research Lab / Explainable computer vision</span>
  <span>Educational research only</span></div>''', unsafe_allow_html=True)

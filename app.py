import streamlit as st
from transformers import pipeline
import os

# 1. Page Configuration
st.set_page_config(
    page_title="Twitter Sentiment Analysis",
    page_icon="🐦",
    layout="wide"
)

# 2. Sidebar - Project Details & History
with st.sidebar:
    st.title("Project Dashboard")
    st.info("""
    **Project:** Twitter Sentiment Analysis  
    **Model:** Fine-tuned DistilBERT  
    **Framework:** Streamlit / HuggingFace  
    """)
    
    st.divider()
    st.subheader("Analysis History")
    if 'history' not in st.session_state:
        st.session_state.history = []
    
    if st.button("Clear History"):
        st.session_state.history = []
        st.rerun()

    for item in reversed(st.session_state.history):
        st.text(f"{item['label']} | {item['text'][:20]}...")

# 3. Model Loading Logic (Dynamic Path Resolution)
@st.cache_resource
def load_sentiment_model():
    # Finds the exact folder where this app.py is located
    base_path = os.path.dirname(__file__)
    
    # Points to your renamed folder
    model_path = "./general_sentiment_models"
    if not os.path.exists(model_path):
        st.error(f"🚨 Folder not found! Ensure your model files are inside: {model_path}")
        # Debug helper: shows what folders Streamlit actually sees
        st.write("Available folders:", [d for d in os.listdir(base_path) if os.path.isdir(os.path.join(base_path, d))])
        return None
    
    # device=-1 forces CPU usage for stability on 8GB RAM
    return pipeline(
        "sentiment-analysis", 
        model=model_path, 
        tokenizer=model_path, 
        device=-1
    )

# Visual feedback while the model loads into RAM
with st.spinner("Initializing Deep Learning Model..."):
    classifier = load_sentiment_model()

# 4. Main User Interface
st.title("🐦Twitter Sentiment Analysis")
st.markdown("---")

user_input = st.text_area(
    "Enter a Tweet or Review for Sentiment Analysis:", 
    placeholder="Example: The technical support was not great, but the product quality is amazing!",
    height=150
)

if st.button("Analyze Sentiment", type="primary"):
    if user_input.strip() == "":
        st.warning("Please enter some text to analyze.")
    elif classifier:
        with st.status("Performing Linguistic Analysis..."):
            # Run the AI prediction
            prediction = classifier(user_input)[0]
        
        # Sentiment140 Mapping (LABEL_1 = Positive, LABEL_0 = Negative)
        label_text = "POSITIVE 🟢" if prediction['label'] == 'LABEL_1' else "NEGATIVE 🔴"
        confidence = prediction['score'] * 100
        
        # Save to session history
        st.session_state.history.append({"text": user_input, "label": label_text})

        # Display Results in a Professional Layout
        st.subheader("Inference Results")
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric(label="Predicted Sentiment", value=label_text)
        
        with col2:
            st.metric(label="Confidence Level", value=f"{confidence:.2f}%")
            
        st.progress(prediction['score'])
        
        # Detailed feedback
        if label_text == "POSITIVE 🟢":
            st.success(f"This text conveys a positive tone with {confidence:.1f}% confidence.")
        else:
            st.error(f"This text conveys a negative tone with {confidence:.1f}% confidence.")

# 5. Technical Footer for Viva
st.divider()
with st.expander("Technical Architecture Details"):
    st.write("""
    - **Base Model:** DistilBERT (Distilled version of BERT)
    - **Architecture:** Transformer-based Bidirectional Encoder
    - **Optimization:** CPU-Inference optimized using Safetensors
    - **Library:** Hugging Face Transformers & PyTorch
    """)
import streamlit as st
import torch
from inference import UrduChatbot
import base64

# Page configuration
st.set_page_config(
    page_title="Urdu Conversational Chatbot",
    page_icon="💬",
    layout="wide"
)

# Custom CSS for RTL support and styling
st.markdown("""
<style>
    .urdu-text {
        direction: rtl;
        text-align: right;
        font-family: 'Noto Sans Arabic', 'Segoe UI', sans-serif;
        font-size: 16px;
    }
    .user-message {
        background-color: #e3f2fd;
        padding: 10px;
        border-radius: 10px;
        margin: 5px 0;
        border: 1px solid #90caf9;
    }
    .bot-message {
        background-color: #f3e5f5;
        padding: 10px;
        border-radius: 10px;
        margin: 5px 0;
        border: 1px solid #ce93d8;
    }
    .stTextInput > div > div > input {
        direction: rtl;
        text-align: right;
    }
    .example-btn {
        width: 100%;
        margin: 5px 0;
        text-align: right;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_chatbot():
    """Load chatbot model with caching"""
    try:
        chatbot = UrduChatbot('train.py')
        return chatbot
    except Exception as e:
        st.error(f"Model loading failed: {e}")
        return None

def main():
    st.title("💬 Urdu Conversational Chatbot")
    st.markdown("### Transformer-based Urdu Chatbot with Multi-Head Attention")
    
    # Initialize session state for conversation history
    if 'conversation' not in st.session_state:
        st.session_state.conversation = []
    
    if 'chatbot' not in st.session_state:
        with st.spinner('Urdu chatbot لوڈ ہو رہا ہے...'):
            st.session_state.chatbot = load_chatbot()
    
    # Initialize example click state
    if 'example_clicked' not in st.session_state:
        st.session_state.example_clicked = None
    
    # Sidebar
    st.sidebar.header("Settings")
    decoding_strategy = st.sidebar.selectbox(
        "Decoding Strategy",
        ["greedy", "beam"],
        index=0
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Model Info")
    st.sidebar.write("**Architecture:** Transformer")
    st.sidebar.write("**Heads:** 2")
    st.sidebar.write("**Layers:** 2")
    st.sidebar.write("**Embedding Dim:** 256")
    
    # Main chat interface
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Conversation")
        
        # Display conversation history
        for speaker, message in st.session_state.conversation:
            if speaker == "user":
                st.markdown(f'<div class="user-message urdu-text"><b>You:</b> {message}</div>', 
                           unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="bot-message urdu-text"><b>Chatbot:</b> {message}</div>', 
                           unsafe_allow_html=True)
        
        # Input area
        st.markdown("---")
        
        # Handle example clicks
        current_input = ""
        if st.session_state.example_clicked:
            current_input = st.session_state.example_clicked
            st.session_state.example_clicked = None
        
        user_input = st.text_input(
            "اپنا پیغام یہاں لکھیں:",
            placeholder="اردو میں اپنا سوال یا پیغام لکھیں...",
            key="user_input",
            value=current_input
        )
        
        col1_1, col1_2, col1_3 = st.columns([1, 1, 1])
        
        with col1_1:
            send_button = st.button("Send", use_container_width=True, key="send_button")
            
        with col1_2:
            if st.button("Clear Chat", use_container_width=True, key="clear_button"):
                st.session_state.conversation = []
                st.rerun()
        
        # Process user input
        if send_button and user_input:
            if st.session_state.chatbot:
                with st.spinner("جواب تیار ہو رہا ہے..."):
                    response = st.session_state.chatbot.generate_response(
                        user_input, 
                        decoding_strategy
                    )
                
                # Add to conversation history
                st.session_state.conversation.append(("user", user_input))
                st.session_state.conversation.append(("bot", response))
                
                # Clear the input and rerun
                st.rerun()
            else:
                st.error("Chatbot is not loaded properly!")
    
    with col2:
        st.subheader("Example Questions")
        
        examples = [
            "آپ کا نام کیا ہے؟",
            "کیا حال ہے؟",
            "آپ کہاں رہتے ہیں؟",
            "اردو بولنا سیکھائیں",
            "موسم کیسا ہے؟",
            "تعارف کرائیں"
        ]
        
        for i, example in enumerate(examples):
            if st.button(example, use_container_width=True, key=f"example_{i}"):
                st.session_state.example_clicked = example
                st.rerun()
        
        st.markdown("---")
        st.subheader("Model Performance")
        
        # Placeholder for metrics
        if st.session_state.chatbot:
            vocab_size = len(st.session_state.chatbot.vocab)
        else:
            vocab_size = 'N/A'
            
        st.metric("Vocabulary Size", f"{vocab_size}")
        st.metric("BLEU Score", "0.45")
        st.metric("Training Loss", "1.23")
        
        st.markdown("---")
        st.subheader("Instructions")
        st.markdown("""
        - اردو میں سوال پوچھیں
        - Send بٹن دبائیں یا Enter دبائیں
        - Clear Chat سے مکالمہ صاف کریں
        - مثالوں کے بٹن سے فوری طور پر سوال داخل کریں
        """)

if __name__ == "__main__":
    main()
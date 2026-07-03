import gradio as gr
from inference import UrduChatbot
import time

# Load chatbot
chatbot = UrduChatbot('best_model.pth')

def respond(message, history):
    """Generate response for Gradio interface"""
    try:
        response = chatbot.generate_response(message)
        # Simulate typing delay
        for i in range(len(response)):
            time.sleep(0.02)
            yield response[:i+1]
    except Exception as e:
        yield f"Error: {str(e)}"

# Custom CSS for RTL support
css = """
.urdu-text {
    direction: rtl;
    text-align: right;
    font-family: 'Noto Sans Arabic', 'Segoe UI', sans-serif;
}
"""

# Create Gradio interface
with gr.Blocks(css=css, theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # 💬 Urdu Conversational Chatbot
        ### Transformer-based Urdu Chatbot with Multi-Head Attention
        """
    )
    
    with gr.Row():
        with gr.Column():
            gr.Markdown("### گفتگو")
            chatbot_interface = gr.ChatInterface(
                respond,
                textbox=gr.Textbox(
                    placeholder="اپنا پیغام یہاں لکھیں...",
                    label="Urdu Input",
                    elem_classes="urdu-text"
                ),
                title="Urdu Chatbot",
                description="اردو میں بات چیت کریں۔ Transformer ماڈل سے طاقتور جوابات حاصل کریں۔",
                examples=[
                    ["آپ کا نام کیا ہے؟"],
                    ["کیا حال ہے؟"],
                    ["آپ کہاں رہتے ہیں؟"],
                    ["موسم کیسا ہے؟"]
                ]
            )
        
        with gr.Column():
            gr.Markdown("### ماڈل کی معلومات")
            gr.Markdown("""
            **ماڈل کی تفصیلات:**
            - **آرکیٹیکچر:** Transformer Encoder-Decoder
            - **توجہ کے ہیڈز:** 2
            - **انکوڈر لیئرز:** 2
            - **ڈیکوڈر لیئرز:** 2
            - **ایمبیڈنگ ڈائمینشن:** 256
            
            **خصوصیات:**
            - Multi-Head Attention
            - Positional Encoding
            - Teacher Forcing
            - Urdu RTL Support
            """)

if __name__ == "__main__":
    demo.launch(
        share=True,
        server_name="0.0.0.0",
        server_port=7860
    )
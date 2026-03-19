import os
import io
import json
import streamlit as st
import markdown
from xhtml2pdf import pisa
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

# Load GEMINI API KEY
load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash-lite",
    temperature=0.7,
    max_output_tokens=512,
)

st.set_page_config(
    page_title="Research Paper",
    page_icon="📄",
    layout="wide"
)

st.title("Research Paper Explanation Tool")

st.markdown("""
Welcome to the AI-powered research paper explainer! 
Select a paper and your preferred explanation style from the **sidebar** to generate an easy-to-understand breakdown.
""")

# Setup Sidebar for all configuration settings
with st.sidebar:
    st.header("⚙️ Configuration")
    
    paper_input = st.selectbox(
        "Select Research Paper Name",
        [
            "Attention Is All You Need",
            "BERT: Pre-training of Deep Bidirectional Transformers",
            "GPT-3: Language Models are Few-Shot Learners",
            "Diffusion Models Beat GANs on Image Synthesis",
            "Cross Validation Holdout Method"
        ],
    )
    
    style_input = st.selectbox(
        "Select Explanation Style",
        [
            "Beginner-Friendly",
            "Technical",
            "Code-Oriented",
            "Mathematical"
        ]
    )

    length_input = st.selectbox(
        "Select Explanation Length",
        [
            "Short (1-2 paragraphs)",
            "Medium (3-4 paragraphs)",
            "Long (Detailed)"
        ]
    )

    st.divider()
    
    # Place Generate button in the sidebar to keep central area focused on output
    generate_clicked = st.button("Generate Explanation", type="primary", use_container_width=True)

chat_template = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an expert research paper explainer. Explain the research paper in a {style} style so that it is easy to understand."
    ),
    (
        "human",
        """
Explain the research paper: "{paper}"

Explanation Style: {style}
Explanation Length: {length}

Requirements:
1. Give a clear summary of the paper
2. Explain the main idea or concept
3. Describe how the method or model works
4. Provide a real-world example
5. Mention advantages and limitations

Use simple headings and bullet points.
"""
    )
])

@st.cache_data(show_spinner=False)
def generate_explanation(paper, style, length):
    """Generates an explanation using the LLM. Caches results to save API calls."""
    chain = chat_template | llm
    return chain.invoke({
        "paper": paper,
        "style": style,
        "length": length
    }).content

st.divider()

HISTORY_FILE = "history.json"

def load_history():
    """Load history from JSON file."""
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r") as f:
                return json.load(f)
        except json.JSONDecodeError:
            return []
    return []

def save_history(history):
    """Save history to JSON file."""
    with open(HISTORY_FILE, "w") as f:
        json.dump(history, f, indent=4)

# Initialize Session State for History
if "history" not in st.session_state:
    st.session_state.history = load_history()

# Main Layout
col1, col2 = st.columns([3, 1])

with col1:
    st.subheader("Generated Explanation")
    
    if generate_clicked:
        with st.spinner(f"Generating {style_input.lower()} explanation for **{paper_input}**..."):
            try:
                # Get the explanation (this will hit the cache if requested previously)
                result_content = generate_explanation(paper_input, style_input, length_input)
                
                # Save to history
                new_entry = {
                    "paper": paper_input,
                    "style": style_input,
                    "length": length_input,
                    "content": result_content
                }
                st.session_state.history.insert(0, new_entry)
                save_history(st.session_state.history)
                
                st.success("Explanation generated successfully!")
                
            except Exception as e:
                st.error(f"An error occurred during generation:\n{e}")

    # Display the most recent generation from history
    if st.session_state.history:
        latest = st.session_state.history[0]
        st.markdown(latest["content"])
        
        # Add download button for the current explanation
        st.download_button(
            label="Download Explanation as Markdown",
            data=latest["content"],
            file_name=f"{latest['paper'].replace(' ', '_')}_{latest['style']}_Explanation.md",
            mime="text/markdown"
        )
    else:
        st.info("👈 Configure your settings in the sidebar and click **Generate Explanation** to begin.")

with col2:
    st.subheader("History Session")
    if not st.session_state.history:
        st.caption("No history yet.")
    else:
        # Display small cards for history items
        for i, item in enumerate(st.session_state.history):
            if i == 0:
                continue # Skip the first one as it is displayed in the main pane
            with st.container(border=True):
                st.caption(f"**{item['paper']}**")
                st.caption(f"{item['style']} | {item['length']}")
                with st.expander("View past explanation"):
                    st.markdown(item["content"])
# streamlit_rag_app.py
# Run with: streamlit run streamlit_rag_app.py

import streamlit as st
import json
import torch
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
import time

# Page configuration
st.set_page_config(
    page_title="Constitutional Law RAG Assistant",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f4e79;
        text-align: center;
        margin-bottom: 2rem;
    }
    .question-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .answer-box {
        background-color: #e8f4fd;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #1f4e79;
        margin: 1rem 0;
        color: #000000 !important;
    }
    .source-box {
        background-color: #f9f9f9;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
        border: 1px solid #ddd;
        color: #000000 !important;
    }
    /* Fix answer text visibility */
    .answer-text {
        color: #000000 !important;
        background-color: #ffffff;
        padding: 15px;
        border-radius: 8px;
        border: 1px solid #ddd;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_rag_system(persist_directory="./rag_db"):
    """Load the saved RAG system - cached so it only loads once"""
    try:
        with st.spinner("🔧 Loading RAG system components..."):
            # Load metadata
            with open(f"{persist_directory}/metadata.json", "r") as f:
                metadata = json.load(f)
            
            # Load embeddings
            embeddings = HuggingFaceEmbeddings(
                model_name=metadata.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2"),
                model_kwargs={'device': 'cuda' if torch.cuda.is_available() else 'cpu'}
            )
            
            # Load ChromaDB
            vectorstore = Chroma(
                persist_directory=persist_directory,
                embedding_function=embeddings,
                collection_name=metadata.get("collection_name", "qa_knowledge_base")
            )
            
            return vectorstore, metadata
            
    except Exception as e:
        st.error(f"❌ Error loading RAG system: {e}")
        st.error("💡 Make sure you've run the setup script first!")
        return None, None

@st.cache_resource
def load_language_model():
    """Load language model - cached so it only loads once"""
    try:
        with st.spinner("🤖 Loading language model..."):
            model_name = "EleutherAI/gpt-neo-1.3B"  # Change to your fine-tuned model if available
            
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None
            )
            
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            
            generator = pipeline(
                "text-generation",
                model=model,
                tokenizer=tokenizer,
                max_new_tokens=150,
                temperature=0.7,
                pad_token_id=tokenizer.eos_token_id
            )
            
            return generator
            
    except Exception as e:
        st.error(f"❌ Error loading language model: {e}")
        return None

def rag_query(question, vectorstore, generator, k=3):
    """Perform RAG query"""
    if not vectorstore or not generator:
        return None, [], 0
    
    start_time = time.time()
    
    try:
        # Retrieve relevant documents
        docs = vectorstore.similarity_search(question, k=k)
        
        if not docs:
            return "❌ No relevant documents found in the knowledge base.", [], time.time() - start_time
        
        # Combine context
        context = "\n\n".join([doc.page_content for doc in docs])
        
        # Create prompt
        prompt = f"""Based on the following context about Indian Constitution, answer the question accurately and concisely:

Context:
{context}

Question: {question}

Answer:"""
        
        # Generate response
        response = generator(prompt, max_new_tokens=100, do_sample=True, temperature=0.7)
        generated_text = response[0]['generated_text']
        answer = generated_text[len(prompt):].strip()
        
        response_time = time.time() - start_time
        
        return answer, docs, response_time
        
    except Exception as e:
        st.error(f"Error generating response: {e}")
        return None, [], 0

def main():
    # Header
    st.markdown('<h1 class="main-header">Constitutional Law RAG Assistant</h1>', unsafe_allow_html=True)
    st.markdown("Ask questions about Indian Constitutional Law and get accurate answers from the knowledge base.")
    
    # Load systems
    vectorstore, metadata = load_rag_system()
    generator = load_language_model()
    
    # Check if systems loaded successfully
    if vectorstore is None or generator is None:
        st.error("Failed to load RAG system. Please check your setup.")
        st.info("Make sure you have:")
        st.info("1. Run the setup script to create the database")
        st.info("2. Saved your RAG system to ./rag_db directory")
        st.info("3. Installed all required packages")
        return
    
    # Success message
    st.success("RAG system loaded successfully!")
    
    # Sidebar
    with st.sidebar:
        st.header("Settings")
        
        # Number of context documents
        k_results = st.slider(
            "Context documents to retrieve",
            min_value=1,
            max_value=5,
            value=3,
            help="More documents = more context but slower processing"
        )
        
        st.header("Sample Questions")
        sample_questions = [
            "What is India according to the Union and its Territory?",
            "How is India defined in terms of its political structure?",
            "What defines the Union of States?",
            "What are the fundamental rights in India?"
        ]
        
        for i, sample in enumerate(sample_questions):
            if st.button(f"{sample[:40]}...", key=f"sample_{i}", help=sample):
                st.session_state.question_input = sample
    
    # Main interface - single column layout
    st.subheader("Ask Your Question")
    
    # Question input
    question = st.text_area(
        "Enter your question about Indian Constitutional Law:",
        height=100,
        key="question_input",
        placeholder="e.g., What is India according to the Union and its Territory?",
        help="Ask any question about Indian Constitutional Law"
    )
    
    # Query buttons
    col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 2])
    
    with col_btn1:
        ask_button = st.button("Get Answer", type="primary", use_container_width=True)
    
    with col_btn2:
        clear_button = st.button("Clear", use_container_width=True)
        if clear_button:
            st.session_state.question_input = ""
            st.rerun()
        
    # Process query
    if ask_button and question.strip():
        with st.spinner("Thinking... Please wait while I search the knowledge base and generate an answer."):
            answer, docs, response_time = rag_query(question, vectorstore, generator, k_results)
        
        if answer:
            # Display answer with proper styling
            st.markdown("### Answer")
            st.markdown(f'<div class="answer-text">{answer}</div>', unsafe_allow_html=True)
            
            # Response metrics
            col_time, col_sources, col_empty = st.columns([1, 1, 2])
            with col_time:
                st.metric("Response Time", f"{response_time:.2f}s")
            with col_sources:
                st.metric("Sources Used", len(docs))
            
            # Show retrieved sources
            if docs:
                with st.expander(f"View {len(docs)} Retrieved Sources", expanded=False):
                    for i, doc in enumerate(docs, 1):
                        st.markdown(f"""
                        <div class="source-box">
                            <strong>Source {i}:</strong><br>
                            <strong>Question:</strong> {doc.metadata.get('question', 'Unknown')}<br>
                            <strong>Answer:</strong> {doc.metadata.get('answer', 'Unknown')}
                        </div>
                        """, unsafe_allow_html=True)
        else:
            st.error("Sorry, I couldn't generate an answer. Please try rephrasing your question.")
    
    elif ask_button:
        st.warning("Please enter a question before clicking 'Get Answer'!")
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: #666;'>"
        "Built with LangChain, ChromaDB, and Streamlit<br>"
        "Constitutional Law RAG Assistant v1.0"
        "</div>", 
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
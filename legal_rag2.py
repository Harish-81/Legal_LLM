

#!pip install langchain chromadb sentence-transformers transformers torch

import json
import chromadb
# NEW (correct for current versions)
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import torch

def load_qa_data(json_file_path):
    with open(json_file_path, 'r', encoding='utf-8') as f:
        qa_data = json.load(f)
    return qa_data

json_file_path = "constitution_qa.json"
qa_data = load_qa_data(json_file_path)
qa_data

print(f"Loaded {len(qa_data)} QA pairs")
print("Sample data:", qa_data[0])

documents = []
for i, qa in enumerate(qa_data):
    # Create document from question + answer
    content = f"Question: {qa['question']}\nAnswer: {qa['answer']}"
    doc = Document(
        page_content=content,
        metadata={
            "question": qa["question"],
            "answer": qa["answer"],
            "id": i
        }
    )
    documents.append(doc)

print(f"Created {len(documents)} documents for embedding")

print("Loading embedding model...")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",  #model
    model_kwargs={'device': 'cuda' if torch.cuda.is_available() else 'cpu'}
)

chroma_client = chromadb.Client()


vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=embeddings,
    client=chroma_client,
    collection_name="qa_knowledge_base"
)

print("✅ Documents successfully embedded and stored in ChromaDB!")

model_name = "EleutherAI/gpt-neo-1.3B"  # model
print("Loading GPT-Neo model...")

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

def rag_query(question, k=3):
    """
    Perform RAG: Retrieve relevant context and generate answer
    """
    print(f"\n🔍 Question: {question}")

    # Retrieve relevant documents
    docs = vectorstore.similarity_search(question, k=k)

    # Combine retrieved context
    context = "\n\n".join([doc.page_content for doc in docs])

    # Create prompt with context
    prompt = f"""You are a helpful legal assistant. 
Use only the context below to answer the user question. 
Answer in one complete sentence. 
Do NOT generate new questions. 

Context:
{context}

User Question: {question}

Final Answer:"""

    # Generate response
    print("🤔 Generating answer...")
    response = generator( max_new_tokens=60,
    do_sample=False,
    temperature=0.3,
    eos_token_id=tokenizer.eos_token_id,
    stop=["Question:", "User Question:"])

    # Extract just the generated answer (remove the prompt)
    generated_text = response[0]['generated_text']
    answer = generated_text[len(prompt):].strip()

    print(f" Answer: {answer}")
    print(f"\n Retrieved context sources:")
    for i, doc in enumerate(docs, 1):
        print(f"  {i}. Q: {doc.metadata['question'][:100]}...")

    return answer, docs

test_questions = [
    "What is India according to the Union and its Territory?",  
]

if qa_data:
    test_questions = [qa_data[0]["question"]]

for question in test_questions:
    rag_query(question)
    print("\n" + "-"*30)

while True:
    user_question = input("\nYour question: ").strip()
    if user_question.lower() in ['quit', 'exit', 'q']:
        break
    if user_question:
        rag_query(user_question)

print("👋 Thanks for using the RAG system!")

#!pip install -U langchain-community

# Mount Google Drive first
from google.colab import drive
drive.mount('/content/drive')

# Use Drive storage (permanent)
persist_directory = "/content/drive/MyDrive/rag_db"

vectorstore_persistent = Chroma.from_documents(
    documents=documents,
    embedding=embeddings,
    persist_directory=persist_directory,
    collection_name="qa_knowledge_base"
)

import os
metadata = {
    "num_documents": len(documents),
    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
    "language_model": model_name,
    "collection_name": "qa_knowledge_base",
    "created_at": str(pd.Timestamp.now()) if 'pd' in globals() else "now"
}

os.makedirs(persist_directory, exist_ok=True)
with open(f"{persist_directory}/metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

print(f"✅ RAG system saved to {persist_directory}")

from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import numpy as np
import time

def evaluate_rag_system(qa_data, vectorstore, generator, max_samples=None):
    """Evaluate the RAG system accuracy"""
    print("\n🧪 Starting RAG System Evaluation...")

    # Load sentence transformer for similarity calculation
    sentence_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

    eval_data = qa_data[:max_samples] if max_samples else qa_data
    results = []

    for i, qa_pair in enumerate(eval_data):
        question = qa_pair["question"]
        ground_truth = qa_pair["answer"]

        print(f"Evaluating {i+1}/{len(eval_data)}: {question[:50]}...")

        # Get RAG prediction
        start_time = time.time()
        try:
            docs = vectorstore.similarity_search(question, k=3)
            context = "\n\n".join([doc.page_content for doc in docs])

            prompt = f"""Based on the following context and your overall knowledge about indian constitution and law, answer the question in one complete sentence :

Context:
{context}

Question: {question}

Answer:"""

            response = generator(prompt, max_new_tokens=100, do_sample=True, temperature=0.7)
            generated_text = response[0]['generated_text']
            predicted_answer = generated_text[len(prompt):].strip()

            response_time = time.time() - start_time

            # Calculate semantic similarity
            embeddings = sentence_model.encode([predicted_answer, ground_truth])
            semantic_similarity = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]

            # Calculate exact match
            exact_match = int(predicted_answer.lower().strip() == ground_truth.lower().strip())

            # Calculate keyword overlap
            gt_words = set(ground_truth.lower().split())
            pred_words = set(predicted_answer.lower().split())
            keyword_overlap = len(gt_words.intersection(pred_words)) / len(gt_words) if gt_words else 0

            # Check if correct context was retrieved
            retrieval_success = int(any(ground_truth.lower() in doc.page_content.lower() for doc in docs))

            result = {
                "question": question,
                "ground_truth": ground_truth,
                "predicted": predicted_answer,
                "exact_match": exact_match,
                "semantic_similarity": float(semantic_similarity),
                "keyword_overlap": keyword_overlap,
                "retrieval_success": retrieval_success,
                "response_time": response_time
            }
            results.append(result)

        except Exception as e:
            print(f"Error evaluating question {i+1}: {e}")
            continue

    return results

def print_evaluation_results(results):
    """Print evaluation metrics"""
    if not results:
        print("❌ No evaluation results to display")
        return

    print("\n" + "="*60)
    print("📊 RAG SYSTEM EVALUATION RESULTS")
    print("="*60)

    # Calculate metrics
    total_samples = len(results)
    exact_matches = sum(r["exact_match"] for r in results)
    avg_semantic_similarity = np.mean([r["semantic_similarity"] for r in results])
    avg_keyword_overlap = np.mean([r["keyword_overlap"] for r in results])
    avg_retrieval_success = np.mean([r["retrieval_success"] for r in results])
    avg_response_time = np.mean([r["response_time"] for r in results])

    print(f"📈 Overall Metrics:")
    print(f"  • Total Samples: {total_samples}")
    print(f"  • Exact Match Accuracy: {exact_matches/total_samples:.2%} ({exact_matches}/{total_samples})")
    print(f"  • Average Semantic Similarity: {avg_semantic_similarity:.3f}")
    print(f"  • Average Keyword Overlap: {avg_keyword_overlap:.2%}")
    print(f"  • Retrieval Success Rate: {avg_retrieval_success:.2%}")
    print(f"  • Average Response Time: {avg_response_time:.2f}s")

    # Performance categories
    high_quality = sum(1 for r in results if r["semantic_similarity"] > 0.8)
    medium_quality = sum(1 for r in results if 0.5 < r["semantic_similarity"] <= 0.8)
    low_quality = sum(1 for r in results if r["semantic_similarity"] <= 0.5)

    print(f"\n🎯 Quality Distribution:")
    print(f"  • High Quality (>0.8): {high_quality} ({high_quality/total_samples:.1%})")
    print(f"  • Medium Quality (0.5-0.8): {medium_quality} ({medium_quality/total_samples:.1%})")
    print(f"  • Low Quality (<0.5): {low_quality} ({low_quality/total_samples:.1%})")

    # Show examples
    if results:
        best_result = max(results, key=lambda x: x["semantic_similarity"])
        worst_result = min(results, key=lambda x: x["semantic_similarity"])

        print(f"\n✅ Best Example (Similarity: {best_result['semantic_similarity']:.3f}):")
        print(f"  Q: {best_result['question']}")
        print(f"  Expected: {best_result['ground_truth']}")
        print(f"  Predicted: {best_result['predicted']}")

        print(f"\n❌ Worst Example (Similarity: {worst_result['semantic_similarity']:.3f}):")
        print(f"  Q: {worst_result['question']}")
        print(f"  Expected: {worst_result['ground_truth']}")
        print(f"  Predicted: {worst_result['predicted']}")

    # Performance assessment
    if avg_semantic_similarity > 0.8:
        print(f"\n🌟 Excellent! Your RAG system is performing very well.")
    elif avg_semantic_similarity > 0.6:
        print(f"\n👍 Good performance. Consider fine-tuning for improvement.")
    else:
        print(f"\n⚠️  Performance needs improvement. Consider:")
        print(f"     • Fine-tuning your language model")
        print(f"     • Adding more training data")
        print(f"     • Experimenting with different embedding models")

def save_evaluation_results(results, filename="rag_evaluation.json"):
    """Save evaluation results to file"""
    evaluation_data = {
        "timestamp": str(pd.Timestamp.now()) if 'pd' in globals() else "evaluation_completed",
        "total_samples": len(results),
        "metrics": {
            "exact_match_accuracy": sum(r["exact_match"] for r in results) / len(results) if results else 0,
            "avg_semantic_similarity": float(np.mean([r["semantic_similarity"] for r in results])) if results else 0,
            "avg_keyword_overlap": float(np.mean([r["keyword_overlap"] for r in results])) if results else 0,
            "retrieval_success_rate": float(np.mean([r["retrieval_success"] for r in results])) if results else 0,
            "avg_response_time": float(np.mean([r["response_time"] for r in results])) if results else 0
        },
        "detailed_results": results
    }

    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(evaluation_data, f, indent=2, ensure_ascii=False)

    print(f"💾 Evaluation results saved to {filename}")

print("\n🚀 Running evaluation on your dataset...")

# Install required packages if not already installed
try:
    from sklearn.metrics.pairwise import cosine_similarity
    from sentence_transformers import SentenceTransformer
except ImportError:
    print("⚠️ Installing required packages for evaluation...")
    import subprocess
    subprocess.check_call(["pip", "install", "scikit-learn", "sentence-transformers"])
    from sklearn.metrics.pairwise import cosine_similarity
    from sentence_transformers import SentenceTransformer

# Run evaluation (limit to first 10 samples for quick test)
evaluation_results = evaluate_rag_system(qa_data, vectorstore, generator, max_samples=10)

# Print and save results
print_evaluation_results(evaluation_results)
save_evaluation_results(evaluation_results)

print(f"\n🎉 RAG system setup, saved, and evaluated successfully!")
print(f"📁 Files created:")
print(f"  • {persist_directory}/ - Saved vector database")
print(f"  • rag_evaluation.json - Evaluation results")
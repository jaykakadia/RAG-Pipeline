"""
=============================================================================
LanceDB + S3 — Vector Database stored directly on AWS S3
=============================================================================
Your senior is right — LanceDB is a vector DB that stores data DIRECTLY on S3.
No server needed. Everyone reads from the same S3 bucket.

How it works:
    ChromaDB:  Data lives in db/chroma_db/ (LOCAL folder — only your machine)
    LanceDB:   Data lives in s3://your-bucket/ (CLOUD — accessible from anywhere)

Setup Steps:
    1. pip install lancedb langchain-community boto3
    2. Create an S3 bucket in AWS console
    3. Set AWS credentials (aws configure or environment variables)
    4. Run this file!

AWS Credentials needed (set via `aws configure` or env vars):
    AWS_ACCESS_KEY_ID=your_access_key
    AWS_SECRET_ACCESS_KEY=your_secret_key
    AWS_DEFAULT_REGION=ap-south-1
=============================================================================
"""

import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage
import lancedb

load_dotenv()


# ╔══════════════════════════════════════════════════════════════╗
# ║  CONFIGURATION                                               ║
# ╚══════════════════════════════════════════════════════════════╝

S3_BUCKET = "s3://jay-rag-vectordb/lancedb"   # ← Change to your bucket name
TABLE_NAME = "rag_documents"

# Your existing embedding model (same one you use with ChromaDB)
embedding_model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")


# ╔══════════════════════════════════════════════════════════════╗
# ║  STEP 1: INGESTION — Store documents on S3 via LanceDB      ║
# ║  (Replaces your 1_ingestion_pipeline.py)                     ║
# ╚══════════════════════════════════════════════════════════════╝

def ingest_documents():
    """
    Load documents, create embeddings, and store on S3.
    
    What happens:
        docs/Google.txt  → Embedding → Stored in s3://jay-rag-vectordb/lancedb/rag_documents/
        docs/Tesla.txt   → Embedding → Stored in s3://jay-rag-vectordb/lancedb/rag_documents/
        ... and so on
    """
    from langchain_community.document_loaders import DirectoryLoader, TextLoader
    from langchain_text_splitters import CharacterTextSplitter
    
    # Step 1: Load documents (same as your 1_ingestion_pipeline.py)
    print("📄 Loading documents from docs/ folder...")
    loader = DirectoryLoader(path="docs", glob="*.txt", loader_cls=TextLoader)
    documents = loader.load()
    print(f"   Loaded {len(documents)} documents")
    
    # Step 2: Split into chunks
    print("✂️  Splitting into chunks...")
    splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    chunks = splitter.split_documents(documents)
    print(f"   Created {len(chunks)} chunks")
    
    # Step 3: Connect to LanceDB on S3
    print(f"🌐 Connecting to LanceDB on S3: {S3_BUCKET}...")
    db = lancedb.connect(S3_BUCKET)
    
    # Step 4: Create embeddings and store
    # We need to create the data in LanceDB's format
    print("🧮 Creating embeddings and storing on S3...")
    
    import time
    data = []
    batch_size = 20
    
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i+batch_size]
        texts = [chunk.page_content for chunk in batch]
        sources = [chunk.metadata.get("source", "unknown") for chunk in batch]
        
        # Get embeddings from Gemini
        embeddings = embedding_model.embed_documents(texts)
        
        for j, (text, source, embedding) in enumerate(zip(texts, sources, embeddings)):
            data.append({
                "id": i + j,
                "text": text,
                "source": source,
                "vector": embedding,
            })
        
        print(f"   Processed {min(i+batch_size, len(chunks))}/{len(chunks)} chunks")
        if i + batch_size < len(chunks):
            time.sleep(2)  # Respect API rate limits
    
    # Step 5: Create or overwrite the table on S3
    print(f"💾 Saving to S3 table: {TABLE_NAME}...")
    table = db.create_table(TABLE_NAME, data=data, mode="overwrite")
    print(f"✅ Done! {len(data)} vectors stored on S3")
    print(f"   Location: {S3_BUCKET}/{TABLE_NAME}/")
    
    return table


# ╔══════════════════════════════════════════════════════════════╗
# ║  STEP 2: RETRIEVAL — Search documents from S3                ║
# ║  (Replaces your 2_retrieval_pipeline.py)                     ║
# ╚══════════════════════════════════════════════════════════════╝

def search_documents(query: str, k: int = 5):
    """
    Search for relevant documents in LanceDB on S3.
    
    What happens:
        1. Your query gets converted to an embedding
        2. LanceDB reads vectors from S3
        3. Finds the k closest matches
        4. Returns the matching document chunks
    
    Anyone with AWS credentials can run this from any machine!
    """
    print(f"\n🔍 Searching S3 for: '{query}'")
    
    # Connect to S3 (this just reads from S3, no local files needed)
    db = lancedb.connect(S3_BUCKET)
    table = db.open_table(TABLE_NAME)
    
    # Create embedding for the query
    query_embedding = embedding_model.embed_query(query)
    
    # Search (LanceDB does cosine similarity search on S3 data)
    results = table.search(query_embedding).limit(k).to_list()
    
    print(f"   Found {len(results)} results")
    for i, result in enumerate(results, 1):
        print(f"\n   📄 Result {i} (distance: {result['_distance']:.4f}):")
        print(f"      Source: {result['source']}")
        print(f"      Text: {result['text'][:150]}...")
    
    return results


# ╔══════════════════════════════════════════════════════════════╗
# ║  STEP 3: ANSWER GENERATION — RAG with S3 backend             ║
# ║  (Replaces your 3_answer_generation.py)                      ║
# ╚══════════════════════════════════════════════════════════════╝

def extract_text(content):
    """Handle Gemini 3 response format (list vs string)."""
    if isinstance(content, list):
        for block in content:
            if block.get("type") == "text":
                return block["text"]
        return str(content)
    return content


def ask_question(query: str):
    """
    Full RAG pipeline using LanceDB on S3.
    
    Flow:
        User Query → Embed → Search S3 → Build prompt → LLM → Answer
    """
    # Step 1: Search S3 for relevant docs
    results = search_documents(query, k=5)
    
    if not results:
        print("❌ No relevant documents found on S3.")
        return
    
    # Step 2: Build prompt (same as your 3_answer_generation.py)
    docs_text = chr(10).join([f"- {r['text']}" for r in results])
    
    combined_input = f"""Based on the following documents, please answer this question: {query}

Documents:
{docs_text}

Please provide a clear, helpful answer using only the information from these documents. 
If you can't find the answer, say "I don't have enough information to answer that."
"""
    
    # Step 3: Get answer from LLM
    model = ChatGoogleGenerativeAI(model="gemini-3-flash-preview", temperature=0)
    messages = [
        SystemMessage(content="You are a helpful assistant."),
        HumanMessage(content=combined_input),
    ]
    
    result = model.invoke(messages)
    answer = extract_text(result.content)
    
    print(f"\n{'='*60}")
    print(f"✅ Answer:")
    print(f"{'='*60}")
    print(answer)
    
    return answer


# ╔══════════════════════════════════════════════════════════════╗
# ║  RUN IT                                                      ║
# ╚══════════════════════════════════════════════════════════════╝

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python 15_s3_lancedb_rag.py ingest    # Upload docs to S3 (run once)")
        print("  python 15_s3_lancedb_rag.py search     # Search docs on S3")
        print("  python 15_s3_lancedb_rag.py ask        # Full RAG with S3")
        sys.exit(1)
    
    command = sys.argv[1].lower()
    
    if command == "ingest":
        ingest_documents()
    
    elif command == "search":
        query = input("Enter search query: ")
        search_documents(query)
    
    elif command == "ask":
        query = input("Enter your question: ")
        ask_question(query)
    
    else:
        print(f"❌ Unknown command: {command}")

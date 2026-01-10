import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import InMemoryVectorStore
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from bedrock_agentcore.runtime import BedrockAgentCoreApp

# Load environment variables
load_dotenv()

# Initialize Bedrock Agent Core App
app = BedrockAgentCoreApp()

# Global agent instance for reuse
_agent_instance = None

def get_agent():
    global _agent_instance
    if _agent_instance is None:
        _agent_instance = RAGAgentGemini()
    return _agent_instance

class RAGAgentGemini:
    def __init__(self, knowledge_file="knowledge_base.txt"):
        self.knowledge_file = knowledge_file
        self.vectorstore = None
        self.rag_chain = None
        self.chat_history = []  # Initialize chat history
        self._setup()
    
    def _load_documents(self):
        """Load and parse documents from text file"""
        with open(self.knowledge_file, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Split by double newlines to get Q&A pairs
        sections = content.strip().split('\n\n')
        documents = []
        
        for section in sections:
            if section.strip():
                documents.append(Document(page_content=section))
        
        return documents
    
    def _setup(self):
        """Initialize the RAG pipeline with Gemini and local embeddings"""
        print("🚀 Initializing RAG Agent with Google Gemini (In-Memory)...")
        
        # Load documents
        print("📄 Loading documents...")
        documents = self._load_documents()
        print(f"   Loaded {len(documents)} documents")
        
        # Create LOCAL embeddings (no API calls, completely free!)
        print("🧠 Loading local embedding model (first time may take a minute)...")
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        print("   ✅ Local embeddings loaded (running on your CPU)")
        
        # Create TRUE in-memory vector store (no persistence)
        print("💾 Creating in-memory vector store (no disk persistence)...")
        self.vectorstore = InMemoryVectorStore.from_documents(
            documents=documents,
            embedding=embeddings
        )
        print("   ✅ Vector store is purely in-memory!")
        
        # Create retriever
        retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 3}
        )
        
        # Initialize Gemini LLM
        print("🤖 Setting up Gemini LLM...")
        llm = ChatGoogleGenerativeAI(
            model="gemini-3-flash-preview"
        )
        
        # Create prompt template
        template = """You are a helpful assistant. 
        
First, search your memory (the following context and chat history) to answer the question.
If the answer is found in the context, use it.
If the answer is NOT in the context, use your general knowledge to answer.

Context from Knowledge Base:
{context}

Chat History:
{history}

Current Question: {question}

Answer:"""
        
        prompt = ChatPromptTemplate.from_template(template)
        
        # Chain that handles history and retrieval
        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)

        self.rag_chain = (
            {
                "context": lambda x: format_docs(retriever.invoke(x["question"])),
                "question": lambda x: x["question"],
                "history": lambda x: x["history"]
            }
            | prompt
            | llm
            | StrOutputParser()
        )
        
        print("✅ RAG Agent initialized successfully!\n")
    
    def query(self, question):
        """Query the RAG agent"""
        if not self.rag_chain:
            raise ValueError("RAG chain not initialized")
        
        # Format history string
        history_str = "\n".join([f"{msg['role']}: {msg['content']}" for msg in self.chat_history])
        
        # Get answer
        answer = self.rag_chain.invoke({
            "question": question,
            "history": history_str
        })
        
        # Update history
        self.chat_history.append({"role": "User", "content": question})
        self.chat_history.append({"role": "Assistant", "content": answer})
        
        # Get relevant documents for reference
        docs = self.vectorstore.similarity_search(question, k=3)
        
        return {
            "answer": answer,
            "source_documents": docs
        }
    
    def interactive_mode(self):
        """Run in interactive mode"""
        print("=" * 60)
        print("🎯 RAG Agent Interactive Mode (Powered by Google Gemini)")
        print("=" * 60)
        print("Type 'quit' or 'exit' to stop\n")
        
        while True:
            question = input("💭 You: ").strip()
            
            if question.lower() in ['quit', 'exit']:
                print("\n👋 Goodbye!")
                break
            
            if not question:
                continue
            
            print("\n🔍 Checking memory & connecting to LLM...\n")
            
            try:
                result = self.query(question)
                print(f"🤖 Agent: {result['answer']}\n")
                if result['source_documents']:
                    print(f"📚 Context used: {len(result['source_documents'])} docs retrieved (if relevant)\n")
                print("-" * 60 + "\n")
            except Exception as e:
                print(f"❌ Error: {e}\n")


# Entrypoint for Bedrock Agent Core
@app.entrypoint
def agent_invoke(payload, context):
    """Handle agent invocations in agent core runtime"""
    print("Received payload", payload)
    print("Received context", context)

    # Extract query from payload
    # Assuming standard dictionary payload, but handling cases where it might be wrapped
    query = payload.get("query") or payload.get("input") or payload.get("prompt")
    
    if not query:
        return {"error": "No query provided in payload"}
    
    # Lazy load agent to avoid startup costs on import if unnecessary (though init happens global above mostly)
    agent = get_agent()
    
    # Use the agent's query method
    result = agent.query(query)
    
    # Return result
    return result


def main():
    # Check for API key
    if not os.getenv("GOOGLE_API_KEY"):
        print("❌ Error: Please set GOOGLE_API_KEY in .env file")
        print("   Get your API key from: https://aistudio.google.com/app/apikey")
        return
    
    # Initialize agent via singleton getter
    agent = get_agent()
    
    # Example queries
    print("=" * 60)
    print("📋 Example Queries")
    print("=" * 60 + "\n")
    
    questions = [
        "Who developed the Cascade Algorithm and when?",
        "What happened during the Azure Tower incident?",
        "How many languages can Project Meridian translate?",
        "Tell me about Marcus Chen's background",
        "What is the capital of France?" # General knowledge test
    ]
    
    for q in questions:
        print(f"❓ Q: {q}")
        try:
            result = agent.query(q)
            print(f"💡 A: {result['answer']}\n")
        except Exception as e:
            print(f"❌ Error: {e}\n")
    
    print()
    
    # Interactive mode
    agent.interactive_mode()


if __name__ == "__main__":
    app.run()
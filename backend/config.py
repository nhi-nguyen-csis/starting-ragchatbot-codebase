import os
from dataclasses import dataclass
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

@dataclass
class Config:
    """Configuration settings for the RAG system"""
    # Anthropic API settings
    ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
    # ANTHROPIC_MODEL: str = "claude-sonnet-4-20250514"
    ANTHROPIC_MODEL = "claude-sonnet-4-6"
    
    # Embedding model settings
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    
    # Document processing settings
    CHUNK_SIZE: int = 800       # Size of text chunks for vector storage
    CHUNK_OVERLAP: int = 100     # Characters to overlap between chunks
    MAX_RESULTS: int = 5         # Maximum search results to return
    MAX_HISTORY: int = 2         # Number of conversation messages to remember
    
    # Course outline summaries: limits on the transcript text sent to Claude
    OUTLINE_TOKEN_BUDGET: int = 8000   # Maximum for a whole course
    OUTLINE_LESSON_TOKENS: int = 750   # Maximum for each lesson
    
    # Database paths
    CHROMA_PATH: str = "./chroma_db"  # ChromaDB storage location
    OUTLINE_CACHE_PATH: str = "./outline_cache.json"  # Saved course outlines

config = Config()



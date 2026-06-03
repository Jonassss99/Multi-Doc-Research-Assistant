# config.py
import os

# Directory configurations
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
DB_DIR = os.path.join(BASE_DIR, "chroma_db")

# Text Chunking parameters
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200

# Embedding Model Identifier (Free open-source model from HuggingFace)
# This model converts text to 384-dimensional dense vectors
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

from dotenv import load_dotenv

# Look for the hidden .env file and load variables into memory
load_dotenv()

# Verify key exists locally (helpful debug checkpoint)
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# The LLM model choice for generation tasks
LLM_MODEL_NAME = "gemini-3.5-flash"
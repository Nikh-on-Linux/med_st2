import json
import logging
import sys
import argparse
import torch
from qdrant_client import QdrantClient
from transformers import AutoTokenizer, AutoModel

# --- Configuration ---

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
# Suppress noisy transformers logs
logging.getLogger("transformers").setLevel(logging.ERROR)

# --- Qdrant & Model Configuration ---
QDRANT_HOST = '172.25.120.212'
QDRANT_PORT = 6333
COLLECTION_NAME = 'med_st2'

# Use the specific Query Encoder model for searching
QUERY_MODEL_NAME = 'ncbi/MedCPT-Query-Encoder'
MODEL_DIMENSION = 768

class QueryEmbedder:
    """
    Loads the MedCPT Query Encoder model to embed search queries.
    """
    def __init__(self, model_name: str):
        import torch
        from transformers import AutoTokenizer, AutoModel
        
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        logging.info(f"Initializing QueryEmbedder on device: {self.device}")
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(model_name).to(self.device)
            self.model.eval() # Set model to evaluation mode
            logging.info(f"Model {model_name} loaded successfully.")
        except Exception as e:
            logging.critical(f"Failed to load query model {model_name}. Error: {e}")
            sys.exit(1)

    def _get_cls_embedding(self, model_output):
        """
        MedCPT uses the [CLS] token embedding for queries.
        Extracts the last_hidden_state of the [CLS] token (index 0).
        """
        # [batch_size, sequence_length, hidden_dim]
        # We want the embedding for the first token, [CLS]
        cls_embedding = model_output.last_hidden_state[:, 0]
        return cls_embedding

    def embed_query(self, query_text: str) -> list[float]:
        """
        Takes a single query string and returns its embedding vector.
        """
        import torch
        logging.info("Embedding query...")
        
        with torch.no_grad():
            # Tokenize the query. No padding/truncation needed for a single query,
            # but we'll add max_length for safety.
            inputs = self.tokenizer(
                [query_text], # Must be a list
                padding=False, 
                truncation=True, 
                return_tensors='pt', 
                max_length=512
            ).to(self.device)
            
            outputs = self.model(**inputs)
            
            # Get the [CLS] embedding
            embedding_tensor = self._get_cls_embedding(outputs)
            
            # Move to CPU, flatten, and convert to a standard list
            query_vector = embedding_tensor.cpu().numpy().flatten().tolist()
            
            logging.info(f"Query embedded into a {len(query_vector)}-dim vector.")
            return query_vector

def search_qdrant(client, collection_name, query_vector, top_k):
    """
    Searches the Qdrant collection for the given vector.
    """
    try:
        search_results = client.search(
            collection_name=collection_name,
            query_vector=query_vector,
            limit=top_k,
            with_payload=True  # We want to get the metadata back
        )
        return search_results
    except Exception as e:
        logging.error(f"Failed to search Qdrant collection '{collection_name}'. Error: {e}")
        return None

def main():
    parser = argparse.ArgumentParser(description="Search a Qdrant collection using a MedCPT query encoder.")
    parser.add_argument(
        "-q", "--query",
        type=str,
        required=True,
        help="The search query text."
    )
    parser.add_argument(
        "-k", "--top_k",
        type=int,
        default=5,
        help="The number of top results to retrieve."
    )
    args = parser.parse_args()

    # --- 1. Initialize Embedder ---
    embedder = QueryEmbedder(QUERY_MODEL_NAME)
    
    # --- 2. Initialize Qdrant Client ---
    try:
        client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
        client.get_collections() # Health check
        logging.info(f"Successfully connected to Qdrant at {QDRANT_HOST}:{QDRANT_PORT}.")
    except Exception as e:
        logging.critical(f"Failed to connect to Qdrant. Is it running at {QDRANT_HOST}:{QDRANT_PORT}?")
        logging.critical(f"Error: {e}")
        sys.exit(1)

    # --- 3. Embed Query ---
    query_vector = embedder.embed_query(args.query)

    # --- 4. Search Qdrant ---
    logging.info(f"Searching collection '{COLLECTION_NAME}' for top {args.top_k} results...")
    results = search_qdrant(client, COLLECTION_NAME, query_vector, args.top_k)

    # --- 5. Display Results ---
    if results:
        print(f"\n--- Search Results for '{args.query}' ---")
        for i, hit in enumerate(results):
            print(f"\nResult {i+1}:")
            print(f"  Score: {hit.score:.4f}")
            print(f"  Chunk ID: {hit.id}")
            if 'labels' in hit.payload:
                print(f"  Labels: {hit.payload['labels']}")
            if 'source_id' in hit.payload:
                print(f"  Source ID: {hit.payload['source_id']}")
            print("  Text:")
            # Pretty print the text content
            text_content = hit.payload.get('text_content', 'No text content found.')
            print(f"    \"{text_content}\"")
            print("-" * 20)
    else:
        logging.warning("Search returned no results or failed.")

if __name__ == "__main__":
    main()
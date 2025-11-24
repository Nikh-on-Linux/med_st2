import json
import logging
import sys
import argparse
import torch
from qdrant_client import QdrantClient
from transformers import AutoTokenizer, AutoModel
from sentence_transformers.cross_encoder import CrossEncoder # For reranking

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

# Model for 1st stage retrieval (fast)
QUERY_MODEL_NAME = 'ncbi/MedCPT-Query-Encoder'
# Model for 2nd stage reranking (slow but accurate)
RERANK_MODEL_NAME = 'ncbi/MedCPT-Cross-Encoder'

# --- Stage 1: Query Embedding ---

class QueryEmbedder:
    """
    Loads the MedCPT Query Encoder model to embed search queries.
    """
    def __init__(self, model_name: str):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        logging.info(f"Initializing QueryEmbedder on device: {self.device}")
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(model_name).to(self.device)
            self.model.eval()
            logging.info(f"Model {model_name} loaded successfully.")
        except Exception as e:
            logging.critical(f"Failed to load query model {model_name}. Error: {e}")
            sys.exit(1)

    def _get_cls_embedding(self, model_output):
        """
        Extracts the last_hidden_state of the [CLS] token (index 0).
        """
        cls_embedding = model_output.last_hidden_state[:, 0]
        return cls_embedding

    def embed_query(self, query_text: str) -> list[float]:
        """
        Takes a single query string and returns its embedding vector.
        """
        logging.info("Embedding query for initial retrieval...")
        with torch.no_grad():
            inputs = self.tokenizer(
                [query_text], # Must be a list
                padding=False, 
                truncation=True, 
                return_tensors='pt', 
                max_length=512
            ).to(self.device)
            
            outputs = self.model(**inputs)
            embedding_tensor = self._get_cls_embedding(outputs)
            query_vector = embedding_tensor.cpu().numpy().flatten().tolist()
            
            logging.info(f"Query embedded into a {len(query_vector)}-dim vector.")
            return query_vector

# --- Stage 2: Reranking ---

class Reranker:
    """
    Loads the MedCPT Cross-Encoder model to re-score [query, document] pairs.
    """
    def __init__(self, model_name: str):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        logging.info(f"Initializing Reranker on device: {self.device}")
        try:
            # Use sentence-transformers CrossEncoder class for simple reranking
            self.model = CrossEncoder(
                model_name, 
                max_length=512, 
                device=self.device
            )
            logging.info(f"Model {model_name} loaded successfully.")
        except Exception as e:
            logging.critical(f"Failed to load rerank model {model_name}. Error: {e}")
            sys.exit(1)

    def rerank_documents(self, query: str, documents: list) -> list:
        """
        Takes the query and a list of Qdrant ScoredPoint objects.
        Returns a list of dictionaries sorted by the new rerank_score.
        """
        # Create [query, passage] pairs for the cross-encoder
        pairs = [(query, doc.payload['text_content']) for doc in documents]
        
        logging.info(f"Reranking {len(pairs)} candidate documents...")
        
        # Predict scores
        # This returns a numpy array of relevance scores
        scores = self.model.predict(pairs, show_progress_bar=False)
        
        # Combine documents with their new scores
        reranked_results = []
        for i, doc in enumerate(documents):
            reranked_results.append({
                'doc': doc,
                'rerank_score': scores[i]
            })
            
        # Sort by the new rerank_score in descending order
        reranked_results.sort(key=lambda x: x['rerank_score'], reverse=True)
        
        logging.info("Reranking complete.")
        return reranked_results

# --- Qdrant Search Function ---

def search_qdrant(client, collection_name, query_vector, candidate_k):
    """
    Searches the Qdrant collection for the given vector.
    """
    try:
        search_results = client.search(
            collection_name=collection_name,
            query_vector=query_vector,
            limit=candidate_k, # Fetch the large candidate pool
            with_payload=True
        )
        return search_results
    except Exception as e:
        logging.error(f"Failed to search Qdrant collection '{collection_name}'. Error: {e}")
        return None

# --- Main Execution ---

def main():
    parser = argparse.ArgumentParser(description="Search and rerank a Qdrant collection.")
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
        help="The FINAL number of results to retrieve (after reranking)."
    )
    parser.add_argument(
        "--candidates",
        type=int,
        default=100,
        help="The number of candidate documents to retrieve from Qdrant for reranking."
    )
    args = parser.parse_args()

    # --- 1. Initialize Embedder and Reranker ---
    embedder = QueryEmbedder(QUERY_MODEL_NAME)
    reranker = Reranker(RERANK_MODEL_NAME)
    
    # --- 2. Initialize Qdrant Client ---
    try:
        client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
        client.get_collections() # Health check
        logging.info(f"Successfully connected to Qdrant at {QDRANT_HOST}:{QDRANT_PORT}.")
    except Exception as e:
        logging.critical(f"Failed to connect to Qdrant. Is it running at {QDRANT_HOST}:{QDRANT_PORT}?")
        logging.critical(f"Error: {e}")
        sys.exit(1)

    # --- 3. Embed Query (Stage 1) ---
    query_vector = embedder.embed_query(args.query)

    # --- 4. Search Qdrant (Stage 1) ---
    logging.info(f"Searching collection '{COLLECTION_NAME}' for top {args.candidates} candidates...")
    initial_results = search_qdrant(client, COLLECTION_NAME, query_vector, args.candidates)

    if not initial_results:
        logging.warning("Initial search returned no results. Exiting.")
        sys.exit(0)
    
    logging.info(f"Retrieved {len(initial_results)} candidates.")

    # --- 5. Rerank Results (Stage 2) ---
    reranked_results = reranker.rerank_documents(args.query, initial_results)

    # --- 6. Display Final Results ---
    
    # Slice to get the final top_k
    final_results = reranked_results[:args.top_k]
    
    print(f"\n--- Top {args.top_k} Reranked Results for '{args.query}' ---")
    
    for i, item in enumerate(final_results):
        hit = item['doc']
        rerank_score = item['rerank_score']
        
        print(f"\nResult {i+1}:")
        print(f"  Rerank Score: {rerank_score:.6f}")
        print(f"  Original Score: {hit.score:.4f}")
        print(f"  Chunk ID: {hit.id}")
        
        if 'labels' in hit.payload:
            print(f"  Labels: {hit.payload['labels']}")
        if 'source_id' in hit.payload:
            print(f"  Source ID: {hit.payload['source_id']}")
            
        print("  Text:")
        text_content = hit.payload.get('text_content', 'No text content found.')
        print(f"    \"{text_content}\"")
        print("-" * 20)

if __name__ == "__main__":
    main()
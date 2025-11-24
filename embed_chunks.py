import ray
import json
import logging
import sys
import argparse
import time
import math
import uuid
from tqdm import tqdm
from qdrant_client import QdrantClient, models
from qdrant_client.http.models import PointStruct

# --- Configuration ---

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

# --- File and Qdrant Configuration ---
JSONL_FILE = './data/chunked_data_with_uuid.jsonl' # CHANGED: Using your new chunk file
QDRANT_HOST = '172.25.120.212'
QDRANT_PORT = 6333
COLLECTION_NAME = 'med_st2' # CHANGED: Using your new collection name
MODEL_NAME = 'ncbi/MedCPT-Article-Encoder'
MODEL_DIMENSION = 768 # ncbi/MedCPT-Article-Encoder uses 768
BATCH_SIZE = 64 # How many docs to send to each worker at a time

# --- Ray Worker Actor ---

@ray.remote(num_gpus=1)  # Assign one GPU to each actor
class EmbeddingWorker:
    """
    A Ray actor that loads the MedCPT model onto a GPU once and
    processes batches of documents to embed and upload them to Qdrant.
    
    This worker uses the 'transformers' library as requested.
    """
    def __init__(self, qdrant_host, qdrant_port, collection_name):
        import torch
        from transformers import AutoTokenizer, AutoModel
        from qdrant_client import QdrantClient
        
        # 1. Load the model and tokenizer onto the GPU
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        logging.info(f"Worker actor initializing model on device: {self.device}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.model = AutoModel.from_pretrained(MODEL_NAME).to(self.device)
        self.model.eval() # Set model to evaluation mode
        
        logging.info(f"Worker actor model {MODEL_NAME} loaded.")
        
        # 2. Connect to the central Qdrant server from the worker
        self.qdrant_host = qdrant_host
        self.qdrant_port = qdrant_port
        self.collection_name = collection_name
        
        try:
            self.qdrant_client = QdrantClient(
                host=self.qdrant_host, 
                port=self.qdrant_port
            )
            self.qdrant_client.get_collections() # Use as a valid health check
            logging.info(f"Worker actor connected to Qdrant at {qdrant_host}:{qdrant_port}")
        except Exception as e:
            logging.error(f"Worker actor FAILED to connect to Qdrant: {e}")
            raise ConnectionError(f"Worker could not connect to Qdrant: {e}")

    def _get_cls_embedding(self, model_output, attention_mask):
        """
        MedCPT uses the [CLS] token embedding.
        Extracts the last_hidden_state of the [CLS] token (index 0).
        """
        cls_embedding = model_output.last_hidden_state[:, 0]
        return cls_embedding

    def embed_and_upload(self, batch):
        """
        Takes a batch of chunk documents, generates embeddings, and uploads to Qdrant.
        """
        import torch

        if not batch:
            return 0
            
        try:
            # 1. Prepare texts for embedding (the page_content)
            # CHANGED: Using 'page_content' from your JSONL
            texts_to_embed = [item['text'] for item in batch]
            
            # 2. Generate embeddings
            with torch.no_grad():
                inputs = self.tokenizer(
                    texts_to_embed, 
                    padding=True, 
                    truncation=True, 
                    return_tensors='pt', 
                    max_length=512
                ).to(self.device)
                
                outputs = self.model(**inputs)
                
                # Get the [CLS] embedding
                embeddings_tensor = self._get_cls_embedding(outputs, inputs['attention_mask'])
                embeddings = embeddings_tensor.cpu().numpy()

            
            # 3. Prepare Qdrant points with metadata
            points = []
            for i, item in enumerate(batch):
                vector = embeddings[i].tolist()
                
                # CHANGED: Create payload from metadata and add text_content
                payload = item['metadata'].copy() # e.g., {"source_id": "...", "labels": "..."}
                payload['text_content'] = item['text'] # Add the chunk text itself
                
                points.append(
                    PointStruct(
                        # CHANGED: Use the pre-generated chunk_id from your file
                        id=item['chunk_id'],
                        vector=vector,
                        payload=payload
                    )
                )

            # 4. Upload the batch to Qdrant
            if points:
                self.qdrant_client.upsert(
                    collection_name=self.collection_name,
                    points=points,
                    wait=True
                )
            return len(points)
            
        except Exception as e:
            logging.error(f"Worker failed to embed/upload batch. Error: {e}")
            return 0

# --- Main Execution ---

def setup_qdrant_collection(client, collection_name, vector_size):
    """
    Checks if the Qdrant collection exists and creates it if not.
    Uses modern, non-deprecated functions.
    """
    try:
        if not client.collection_exists(collection_name=collection_name):
            logging.info(f"Collection '{collection_name}' not found. Creating it...")
            client.create_collection(
                collection_name=collection_name,
                vectors_config=models.VectorParams(
                    size=vector_size, 
                    distance=models.Distance.COSINE
                )
            )
            logging.info(f"Collection '{collection_name}' created successfully.")
        else:
            logging.info(f"Collection '{collection_name}' already exists. Will upsert data.")
            
    except Exception as e:
        logging.critical(f"Failed to setup Qdrant collection: {e}")
        logging.critical(f"Please ensure Qdrant server is running at {QDRANT_HOST}:{QDRANT_PORT} and is accessible.")
        sys.exit(1)

def load_and_prepare_data():
    """
    Loads the chunked_data_with_uuid.jsonl file.
    """
    logging.info(f"Loading chunks from {JSONL_FILE}...")
    docs_to_process = []
    try:
        with open(JSONL_FILE, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip(): # ensure line is not empty
                    doc = json.loads(line)
                    docs_to_process.append({
                        "chunk_id": doc['chunk_id'],
                        "text": doc['page_content'],
                        "metadata": doc['metadata']
                    })
    except FileNotFoundError:
        logging.critical(f"Input file not found: {JSONL_FILE}")
        sys.exit(1)
    except json.JSONDecodeError as e:
        logging.critical(f"Failed to parse JSONL file. Error: {e}")
        sys.exit(1)
    except Exception as e:
        logging.critical(f"Failed to load {JSONL_FILE}: {e}")
        sys.exit(1)
        
    logging.info(f"Prepared {len(docs_to_process)} valid documents for embedding.")
    return docs_to_process

def main():
    parser = argparse.ArgumentParser(description="Embed and store chunks in Qdrant using Ray.")
    parser.add_argument(
        "--address",
        type=str,
        default=None,
        help="Ray cluster address (e.g., 'auto' or 'ray://<head_node_ip>:10001')."
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Number of parallel embedding workers (actors) to create. Should be <= number of GPUs."
    )
    args = parser.parse_args()

    # --- 1. Connect to Ray ---
    try:
        if args.address:
            ray.init(address=args.address, logging_level=logging.ERROR)
        else:
            ray.init(logging_level=logging.ERROR)
        logging.info("Ray cluster connected.")
        
        available_gpus = ray.cluster_resources().get("GPU", 0)
        if args.num_workers > available_gpus:
            logging.warning(
                f"Requested {args.num_workers} workers but only {available_gpus} GPUs are available."
            )
            args.num_workers = int(available_gpus)
            if args.num_workers == 0:
                logging.error("No GPUs available in the cluster. Exiting.")
                logging.error("Set num_gpus=0 in the @ray.remote decorator to run on CPU (very slow).")
                ray.shutdown()
                sys.exit(1)
            logging.warning(f"Proceeding with {args.num_workers} workers.")
            
    except Exception as e:
        logging.critical(f"Failed to connect to Ray: {e}")
        sys.exit(1)

    # --- 2. Load and Prepare Data ---
    docs_to_process = load_and_prepare_data()
    if not docs_to_process:
        logging.info("No documents to process. Exiting.")
        ray.shutdown()
        sys.exit(0)

    # --- 3. Setup Qdrant Collection (on main thread) ---
    try:
        client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
        client.get_collections() 
        logging.info(f"Successfully connected to Qdrant at {QDRANT_HOST}:{QDRANT_PORT}.")
        setup_qdrant_collection(client, COLLECTION_NAME, MODEL_DIMENSION)
    except Exception as e:
        logging.critical(f"Failed to connect to Qdrant at {QDRANT_HOST}:{QDRANT_PORT}. Error: {e}")
        ray.shutdown()
        sys.exit(1)

    # --- 4. Create Ray Actor Pool ---
    logging.info(f"Creating a pool of {args.num_workers} embedding workers...")
    try:
        worker_pool = [
            EmbeddingWorker.remote(QDRANT_HOST, QDRANT_PORT, COLLECTION_NAME) 
            for _ in range(args.num_workers)
        ]
        init_tasks = [actor.embed_and_upload.remote([]) for actor in worker_pool]
        ray.get(init_tasks)
        logging.info("All workers are initialized and connected to Qdrant.")
    except Exception as e:
        logging.critical(f"Failed to create worker pool. An actor may have failed to start. Error: {e}")
        ray.shutdown()
        sys.exit(1)

    # --- 5. Dispatch Batches to Workers ---
    batches = [
        docs_to_process[i:i + BATCH_SIZE] 
        for i in range(0, len(docs_to_process), BATCH_SIZE)
    ]
    logging.info(f"Divided {len(docs_to_process)} documents into {len(batches)} batches.")

    task_refs = []
    actor_index = 0
    for batch in batches:
        actor = worker_pool[actor_index]
        task_refs.append(actor.embed_and_upload.remote(batch))
        actor_index = (actor_index + 1) % args.num_workers

    # --- 6. Track Progress ---
    total_embedded = 0
    with tqdm(total=len(docs_to_process), desc="Embedding and Uploading") as pbar:
        while task_refs:
            ready_refs, remaining_refs = ray.wait(task_refs, num_returns=1)
            
            try:
                num_processed = ray.get(ready_refs[0])
                total_embedded += num_processed
                pbar.update(num_processed)
            except ray.exceptions.RayTaskError as e:
                logging.error(f"A worker task crashed while processing a batch: {e}")
            
            task_refs = remaining_refs

    ray.shutdown()
    logging.info("--- Embedding and Upload Complete ---")
    logging.info(f"Successfully embedded and uploaded {total_embedded} documents to Qdrant.")
    logging.info(f"Collection '{COLLECTION_NAME}' at {QDRANT_HOST}:{QDRANT_PORT} is ready.")

if __name__ == "__main__":
    main()
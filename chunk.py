import json
import uuid  # Import the UUID library
# This is the corrected import line:
from langchain_text_splitters import RecursiveCharacterTextSplitter
from typing import List, Dict, Any

def load_data(filepath: str) -> Dict[str, Any]:
    """Loads the JSON data from the specified file."""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        print(f"Successfully loaded {len(data)} documents from '{filepath}'.")
        return data
    except FileNotFoundError:
        print(f"Error: The file '{filepath}' was not found.")
        return {}
    except json.JSONDecodeError:
        print(f"Error: Could not decode JSON from '{filepath}'.")
        return {}

def chunk_documents(data: Dict[str, Any], chunk_size: int = 192, chunk_overlap: int = 35) -> List[Any]:
    """
    Processes the loaded data, splits the 'CONTEXTS' text, and returns
    a list of LangChain Document objects.
    """
    
    print(f"Starting chunking process with chunk_size={chunk_size} and chunk_overlap={chunk_overlap}...")
    
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ". ", " ", ""],
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        is_separator_regex=False,
    )

    all_chunks = []
    
    for doc_id, content in data.items():
        text_to_split = content.get("CONTEXTS")
        labels = content.get("LABELS", [])
        
        if not text_to_split:
            print(f"Warning: Skipping doc_id {doc_id} due to missing 'CONTEXTS'.")
            continue
            
        metadata = {
            "source_id": doc_id,
            "labels": ", ".join(labels)  # Join labels into a single string
        }
        
        chunks = text_splitter.create_documents(
            texts=[text_to_split],
            metadatas=[metadata]
        )
        
        all_chunks.extend(chunks)

    print(f"Created a total of {len(all_chunks)} chunks.")
    return all_chunks

def save_chunks_to_jsonl(chunks: List[Any], filepath: str) -> None:
    """
    Saves the list of Document objects to a JSONL file,
    adding a unique UUID to each chunk.
    """
    
    print(f"\nSaving {len(chunks)} chunks to '{filepath}'...")
    try:
        with open(filepath, 'w', encoding='utf-8') as f:
            for chunk in chunks:
                # Generate a new unique ID for each chunk
                chunk_id = str(uuid.uuid4())
                
                # Create a dictionary for the current chunk
                data_record = {
                    "chunk_id": chunk_id,
                    "page_content": chunk.page_content,
                    "metadata": chunk.metadata
                }
                
                # Convert dict to JSON string and write to file
                json_string = json.dumps(data_record)
                
                # Write the JSON string as a new line
                f.write(json_string + '\n')
        
        print(f"Successfully saved chunks with UUIDs to '{filepath}'.")
        
    except IOError as e:
        print(f"Error: Could not write to file '{filepath}'. Reason: {e}")
    except Exception as e:
        print(f"An unexpected error occurred during saving: {e}")

def main():
    """Main function to run the data loading, chunking, and saving."""
    
    INPUT_FILE_PATH = "./data/processed_data.json"
    OUTPUT_FILE_PATH = "./data/chunked_data_with_uuid.jsonl" # Output file name
    
    # Load the data
    data = load_data(INPUT_FILE_PATH)
    
    if not data:
        print("Exiting due to data loading errors.")
        return

    # Create the chunks
    chunks = chunk_documents(data, chunk_size=500, chunk_overlap=300)

    # Save the chunks to JSONL
    if chunks:
        save_chunks_to_jsonl(chunks, OUTPUT_FILE_PATH)
    else:
        print("No chunks were created. Output file will be empty.")

if __name__ == "__main__":
    main()
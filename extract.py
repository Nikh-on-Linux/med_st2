import logging
import json

logger = logging.getLogger(__name__)

RAW_DATA = "./data/raw.json"
PROCESSED_DATA = {}

def extract():
    # Load the Json file
    with open(RAW_DATA,"r") as f:
        raw_object = json.load(f)

    for key, value in raw_object.items():
        if(value["CONTEXTS"]):
            flatten_text = ""
            for i in value["CONTEXTS"]:
                flatten_text += i + " "                
        PROCESSED_DATA[key] = {"LABELS":value["LABELS"],"CONTEXTS":flatten_text}
        
    with open("./data/processed_data.json","w") as a:
        json.dump(PROCESSED_DATA,a)  
if __name__ == "__main__":
    extract()
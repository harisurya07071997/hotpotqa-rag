import json
import yaml
import numpy as np
from collections import defaultdict
from sentence_transformers import SentenceTransformer



class HotpotQARetriever:
    
    def __init__(self, config_path, corpus_path: str, index_path: str):

        # load config YAML file
        with open(config_path, "r") as file:
            self.config= yaml.safe_load(file)
        
        with open(corpus_path, "r", encoding= "utf-8") as file:
            self.corpus= json.load(file)

        # load embedding model
        self.model= SentenceTransformer(self.config["embedding"]["model_name"], device= self.config["embedding"]["device"])


    def embed_query(self, question: str):
        """
        function to embed the query and convert the text into numerical vector representation
        """

        # extract question embedding
        query_embedding= self.model.encode(question, normalize_embeddings= True, convert_to_numpy= True)

        return query_embedding.astype(np.float32, copy= False)

    




def main():

    query= "Which magazine was started first Arthur's Magazine or First for Women?"

    retriever= HotpotQARetriever(config_path, corpus_path= corpus_path, index_path= index_path)

    #print(retriever._candidate_document_filtering(question_id= "5a7a06935542990198eaf050"))



if __name__ == "__main__":

    config_path= "./hotpotqa_rag/embedding/Config.yaml"
    corpus_path= "./hotpotqa_rag/dataset/Processed/train/train_corpus.json"
    index_path= ""
    main()

    exit(0)
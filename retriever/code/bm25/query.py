import re
import json
import yaml
import bm25s
import unicodedata
import numpy as np
from pathlib import Path

# load config YAML file, bm25 index file and q_id_to_index JSON file
# normalize or preprocess the question text 
# tokenize the question text
# retrieve and return the top k documents containing lexical relevance



class HotpotQABM25Retriever:

    def __init__(self, config: dict, index_path: str, q_to_index_path: str):

        self.config= config

        # load question id -> candidate ids files
        with open(q_to_index_path, "r", encoding= "utf-8") as file:
            self.q_to_index= json.load(file)

        # load bm25 index
        self.retriever= bm25s.BM25.load(index_path, mmap= True)
        self.num_docs= self.retriever.scores["num_docs"]
        

    def normalize_text(self, text: str):
        """
        Normalize text while preserving meaningful punctuation
        and multilingual content for BM25 preprocessing.
        """

        # Normalize Unicode
        text = unicodedata.normalize("NFKC", text)

        # Remove invisible formatting characters
        text = "".join(
            char for char in text
            if unicodedata.category(char) != "Cf"
        )

        # Remove straight double quotation marks
        text = text.replace('"', '')

        # Convert to lowercase
        text = text.lower()

        # Normalize whitespace
        text = re.sub(r"\s+", " ", text).strip()

        return text


    
    def run(self, question: str, question_id: str, top_k: int):
        """
        function to retrieve top k lexical relevance documents using bm25 keyword search retrieval pipeline
        """

        # preprocess
        question= self.normalize_text(question)

        # tokenize
        query_tokens= bm25s.tokenize(question, stopwords="en")

        # question specific candidate document filtering
        weight_mask= np.zeros(self.num_docs, dtype= np.bool_)
        candidate_ids= np.asarray(self.q_to_index[question_id], dtype= np.int64)
        weight_mask[candidate_ids] = True

        # retrieve top k documents
        top_k_indices, scores= self.retriever.retrieve(query_tokens, 
                                                       k= top_k, 
                                                       weight_mask= weight_mask,
                                                       )

        top_k_indices, scores= list(top_k_indices[0]), list(scores[0])

        # retain only the restricted candidate documents
        filtered_results= [(idx, score) for idx, score in zip(top_k_indices, scores) if idx in candidate_ids]

        scores= [score for _,score in filtered_results]
        top_k_indices= [idx for idx, _ in filtered_results]


        return scores, top_k_indices



def main():

    retriever= HotpotQABM25Retriever(config, index_path, q_id_to_index_path)

    question= "What government position was held by the woman who portrayed Corliss Archer in the film Kiss and Tell?"
    question_id= "5a8c7595554299585d9e36b6"
    
    scores, top_k_indices= retriever.run(question, question_id, top_k= TOP_K)

    print("scores: ", scores)
    print("Top k Indices: ", top_k_indices)
    



if __name__ == "__main__":

    config_path= "./hotpotqa_rag/retriever/Config.yaml"

    with open(config_path, "r") as file:
        config= yaml.safe_load(file)

    TOP_K= config["lexical_retrieval"]["top_k"]
    
    index_path= Path(config["dataset"]["validation_path"]) / "valid_index_bm25" 
    q_id_to_index_path= Path(config["dataset"]["validation_path"]) / "validation_q_id_to_index_map.json"

    main()    

    exit(0)


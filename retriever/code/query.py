import json
import yaml
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import time
from pathlib import Path


class HotpotQARetriever:

    prepended_text= "Represent this sentence for searching relevant passages: "
    
    def __init__(self, config: str, index_path: str, q_to_index_path: str):

        self.config= config
        
        start= time.perf_counter()
        with open(q_to_index_path, "r", encoding= "utf-8") as file:
            self.q_to_index= json.load(file)

        print(f"Question ID -> Candidate ID map : {time.perf_counter() - start:.2f} seconds.")

        start= time.perf_counter()
        self.index= faiss.read_index(str(index_path))

        print(f"FAISS Index: {time.perf_counter() - start:.2f} seconds.")

        # load embedding model
        start= time.perf_counter()
        self.model= SentenceTransformer(self.config["embedding"]["model_name"], device= self.config["embedding"]["device"])

        print(f"Embedding Model: {time.perf_counter() - start:.2f} seconds")


    def embed_query(self, question: str):
        """
        function to embed the query and convert the text into numerical vector representation
        """

        # extract question embedding
        question= self.prepended_text + question
        query_embedding= self.model.encode(question, normalize_embeddings= True, convert_to_numpy= True)

        return query_embedding.astype(np.float32, copy= False)


    def run(self, question: str, question_id: str, top_k: int):
        """
        retrieval system that process the following:
        question -> question vector -> question specific candidate vector indices -> similarity search between question to candidate vectors -> top k indices and scores
        """

        # convert to question embedding vector
        q_vector= self.embed_query(question).reshape(1, -1)    # (384,) -> (1,384)

        # fetch question specific candidate vector indices
        candidate_ids= np.array(self.q_to_index[question_id], dtype= np.int64)

        # extract corresponding embeddings of candidate vector indices
        selector= faiss.IDSelectorArray(candidate_ids)
        params= faiss.SearchParameters(sel= selector)

        # similarity search
        scores, top_k_indices= self.index.search(q_vector, k= top_k, params= params)   # (384, N) @ (384, 1),  -> (N, 1)

        return list(scores[0]), list(top_k_indices[0])



def main():

    question= "Which magazine was started first Arthur's Magazine or First for Women?"
    question_id= "5a7a06935542990198eaf050"

    retriever= HotpotQARetriever(config, index_path= index_path, q_to_index_path= q_to_index_path)

    k= 5
    scores, indices= retriever.run(question, question_id, top_k= k)

    print(f"Top {k} similarity scores: {scores}")
    print(f"Top {k} ranked indices: {indices}")


if __name__ == "__main__":

    config_path= "./hotpotqa_rag/embedding/Config.yaml"
    
    with open(config_path, "r") as file:
        config= yaml.safe_load(file)
    
    index_path= Path(config["dataset"]["train_path"] / "train.index")
    q_to_index_path= Path(config["dataset"]["train_path"] / "train_q_id_to_index_map.json")

    main()

    exit(0)
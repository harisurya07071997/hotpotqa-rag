
import yaml
from pathlib import Path
from ..dense.query import HotpotQADenseRetriever
from ..bm25.query import HotpotQALexicalRetriever


config_path= "./hotpotqa_rag/retriever/Config.yaml"

with open(config_path, "r") as file:
    config= yaml.safe_load(file)

dense_index_path= Path(config["dataset"]["validation_path"]) / "validation.index"
lexical_index_path= Path(config["dataset"]["validation_path"]) / "valid_index_bm25"

q_id_to_index_path= Path(config["dataset"]["validation_path"]) / "validation_q_id_to_index_map.json"

# initialize dense and lexical retriever system
dense_retriever= HotpotQADenseRetriever(config, dense_index_path, q_id_to_index_path)
lexical_retriever= HotpotQALexicalRetriever(config, lexical_index_path, q_id_to_index_path)


class HotpotQAHybridRetriever:

    def __init__(self, config):

        self.config= config


    def retrieve_dense(self, retriever, question: str, question_id: str, top_k: int):
        """
        retrieve the top k ranking documents using semantic search technique 
        """

        _, indices= retriever.run(question, question_id, top_k)

        return indices

    def retrieve_lexical(self, retriever, question: str, question_id:str, top_k: int):
        """
        retrieve top k ranking documents using bm25 lexical search technique
        """

        _, indices= retriever.run(question, question_id, top_k)

        return indices
    

    def rrf(self, ranking_list: list, k: int= 60, beta: float= 0.7):
        """
        conbine both the ranking results into a unified ranking based on document position using Reciprocal Rank Fusion (RRF)
        """

        id_to_score_map= {}

        for idx, ranking in enumerate(ranking_list):

            if idx != 0:
                beta= 1 - beta

            for rank_idx, doc_id in enumerate(ranking, start= 1):
                rrf_score= beta / (k + rank_idx)

                if doc_id not in id_to_score_map:
                    id_to_score_map[int(doc_id)]= rrf_score

                else:
                    id_to_score_map[int(doc_id)] += rrf_score

        fused_ranking= sorted(id_to_score_map.items(), key= lambda item: item[1], reverse= True)

        return fused_ranking
    

    def run(self, question: str, question_id: str, top_k: int):
        """
        Hybrid Retrieval Pipeline: combine multiple retrieval techniques and rank them using Reciprocal Rank Fusion (RRF)
        """

        # dense retrieval results
        dense_results= self.retrieve_dense(dense_retriever, question, question_id, top_k= self.config["dense_retrieval"]["top_k"])

        # bm25 lexical retrieval results
        lexical_results= self.retrieve_lexical(lexical_retriever, question, question_id, top_k= self.config["lexical_retrieval"]["top_k"])

        # reciprocal rank fusion: merging rankings from multiple retrieval systems
        fused_ranking= self.rrf([dense_results, lexical_results], k= config["hybrid_retrieval"]["smoothing_constant"], beta= config["hybrid_retrieval"]["beta"])[:top_k]

        scores= [score for _, score in fused_ranking]
        top_k_indices= [doc_id for doc_id, _ in fused_ranking]

        return scores, top_k_indices


def main():

    # Hybrid Retriever
    question_id= "5a8c7595554299585d9e36b6"
    question= "What government position was held by the woman who portrayed Corliss Archer in the film Kiss and Tell?"

    hybrid_retriever= HotpotQAHybridRetriever(config)

    TOP_K= config["hybrid_retrieval"]["top_k"]
    scores, indices= hybrid_retriever.run(question, question_id, top_k= TOP_K)

    print(f"Top {TOP_K} scores: {scores}")
    print(f"Top {TOP_K} indices: {indices}")



if __name__ == "__main__":

    main()

    exit(0)

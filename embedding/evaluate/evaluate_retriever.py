import yaml
import json
from pathlib import Path
from ..code.query import HotpotQARetriever
import pandas as pd

class HotpotQARetrieverEvaluation:

    def __init__(self, valid_dir_path):

        corpus_file_path= Path(valid_dir_path / "valid_corpus.json")
        if not corpus_file_path.is_file():
            raise FileNotFoundError(f"corpus File is not Found: {valid_dir_path}")

        with open(corpus_file_path, "r", encoding= "utf-8") as file:
            self.corpus= json.load(file)


    def fetch_metadata_from_ids(self, scores, indices):
        """
        fetch metadata from the corresponding candidate indices
        """

        retrieved_documents= []
        rank= 1
        for score, idx in zip(scores, indices):

            # fetch document of the given index
            document= self.corpus[idx]
            document["score"]= score
            document["rank"]= rank

            retrieved_documents.append(document)
            rank += 1

        return retrieved_documents

    def deduplicate_facts(self, facts):
        """
        remove duplicate supporting facts
        """
        modified_facts= []

        for fact in facts:
            if fact not in modified_facts:
                modified_facts.append(fact)

        return modified_facts


    def evaluate(self, retrieved_documents, gt_documents):
        """
        retriever evaluation pipeline
        """

        if "supporting_facts" in gt_documents:
            supporting_facts= gt_documents["supporting_facts"]  
        else:
            raise ValueError("supporting_facts key not found in ground-truth document")

        # de-duplicate supporting facts to avoid miscalculations
        supporting_facts= self.deduplicate_facts(supporting_facts)

        total_relevant_documents= len(supporting_facts)
        top_k_documents= len(retrieved_documents)
        relevant_documents= []

        if total_relevant_documents == 0:
            raise ValueError("supporting_facts is empty")

        if top_k_documents == 0:
            return 0.0, 0.0
        

        for gt in supporting_facts:

            gt_title= gt["title"]
            gt_sentence_id= gt["sentence_id"]

            for candidate in retrieved_documents:
                pred_title= candidate["title"]
                pred_sentence_id= candidate["sentence_id"]

                if gt_title == pred_title and gt_sentence_id == pred_sentence_id:
                    relevant_documents.append(candidate)

        precision_k= len(relevant_documents) / top_k_documents
        recall_k= len(relevant_documents) / total_relevant_documents

        return {f"precision@{top_k_documents}": precision_k, 
                f"recall@{top_k_documents}": recall_k,
                #f"mrr@{top_k_documents}": mrr_k
                }



def main():

    validation_path= Path(config["dataset"]["validation_path"])
    
    with open(validation_path / "valid_ground_truth.json", "r", encoding= "utf-8") as file:
        ground_truth= json.load(file)

    index_path= validation_path / "validation.index"
    q_to_index_path= validation_path / "validation_q_id_to_index_map.json"

    retriever= HotpotQARetriever(config, index_path, q_to_index_path)
    evaluator= HotpotQARetrieverEvaluation(validation_path)

    results= []

    for gt_documents in ground_truth:

        top_scores, top_indices= retriever.run(gt_documents["question"], gt_documents["question_id"], top_k= config["retrieval"]["top_k"]) 

        retrieved_documents= evaluator.fetch_metadata_from_ids(top_scores, top_indices)

        result= evaluator.evaluate(retrieved_documents, gt_documents)

        results.append({"question_id": gt_documents["question_id"], **result})


    df= pd.DataFrame(results)

    output_path= Path(config["dataset"]["output_path"])
    output_path.mkdir(parents=True, exist_ok=True)

    output_path = output_path / "retrieval_evaluation.csv"
    df.to_csv(output_path, index=False)

    print(f"Evaluation results saved to: {output_path}")

        
    




if __name__ == "__main__":

    config_path= "./hotpotqa_rag/embedding/Config.yaml"

    with open(config_path, "r") as file:
        config= yaml.safe_load(file)

    main()
    exit(0)

        
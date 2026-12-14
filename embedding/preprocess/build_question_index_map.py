import yaml
import json
from pathlib import Path
from collections import defaultdict


def save_json(out_data: json, save_path: str):
    """
    function to save the mapping in disk
    """

    with open(save_path, "w", encoding= "utf-8") as file:
        json.dump(out_data, file, indent= 4)

    print(f"Question ID -> Vector Index Mapping saved Successfully: {save_path}")



def question_id_to_index_map(corpus):
    """
    function to map the question id to the corresponding FAISS vector index
    """

    q_id_to_idx= defaultdict(list)

    for idx, elem in enumerate(corpus):

        question_id= elem["question_id"]

        q_id_to_idx[question_id].append(idx)

    return q_id_to_idx


def main():

    train_corpus_path= Path(config["dataset"]["train_path"]) / "train_corpus.json"
    valid_corpus_path= Path(config["dataset"]["validation_path"]) / "valid_corpus.json"

    with open(train_corpus_path, "r", encoding= "utf-8") as f:
        train_corpus= json.load(f)

    with open(valid_corpus_path, "r", encoding="utf-8") as f:
        valid_corpus= json.load(f)

    train_q_id_to_index= question_id_to_index_map(train_corpus)
    valid_q_id_to_index= question_id_to_index_map(valid_corpus)

    train_q_id_to_index_path= Path(config["dataset"]["train_path"]) / "train_q_id_to_index_map.json"
    valid_q_id_to_index_path= Path(config["dataset"]["validation_path"]) / "validation_q_id_to_index_map.json"

    save_json(train_q_id_to_index, train_q_id_to_index_path)
    save_json(valid_q_id_to_index, valid_q_id_to_index_path)    


if __name__ == "__main__":

    config_path= "./hotpotqa_rag/embedding/Config.yaml"

    with open(config_path, "r") as file:
        config= yaml.safe_load(file)

    main()

    exit(0)

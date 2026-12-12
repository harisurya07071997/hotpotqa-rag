import faiss
import yaml
import numpy as np
from pathlib import Path


ROOT= Path(__file__).resolve().parents[1]


# faiss index creation
def build_faiss_index(embeddings: np.array, output_dir: Path, mode: str):
    """
    Function to build the vector database indexing using FAISS
    """

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # embedding dimension
    dimension= embeddings.shape[-1]

    # initialize inner product (exact brute-force inner-product search)
    index= faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    index_path= out_path / f"{mode}.index"

    # save index
    faiss.write_index(index, str(index_path))

    print(f"{mode} index was created and stored in {output_dir} successfully")


def main(config):

    dataset_path= config["dataset"]["input_dir"]
    train_embed_path= Path(dataset_path) / "train" / "train_embeddings.npy"
    valid_embed_path= Path(dataset_path) / "validation" / "validation_embeddings.npy"

    if not train_embed_path.is_file() or not valid_embed_path.is_file():
        raise FileNotFoundError(f"Embeddings files not found. Check whether the embedding.npy files exists in both train and validation in {dataset_path}")

    train_embeddings= np.load(train_embed_path)
    valid_embeddings= np.load(valid_embed_path)

    # train index creation
    build_faiss_index(train_embeddings, output_dir= dataset_path, mode= "train")
    build_faiss_index(valid_embeddings, output_dir= dataset_path, mode= "validation")

    print(f"FAISS vector Indexing is successfully build and saved in {dataset_path}")



if __name__ == "__main__":

    with open("./hotpotqa_rag/embedding/Config.yaml", "r") as file:
        config= yaml.safe_load(file)

    main(config)

    exit(0)    

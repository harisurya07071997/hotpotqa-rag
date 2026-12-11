import faiss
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

    # initialize inner product (no vector search efficiency)
    index= faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    index_path= out_path / f"{mode}.index"

    # save index
    faiss.write_index(index, str(index_path))

    print(f"{mode} index was created and stored in {output_dir} successfully")



if __name__ == "__main__":

    OUT_DIR= ROOT / "artifacts" / "vector_index"

    train_embed_path= ROOT / "artifacts" / "embeddings" / "train_embeddings.npy"
    valid_embed_path= ROOT / "artifacts" / "embeddings" / "validation_embeddings.npy"

    train_embeddings= np.load(train_embed_path)
    valid_embeddings= np.load(valid_embed_path)

    # train index creation
    build_faiss_index(train_embeddings, output_dir= OUT_DIR, mode= "train")
    build_faiss_index(valid_embeddings, output_dir= OUT_DIR, mode= "validation")

    exit(0)

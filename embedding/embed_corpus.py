# pip install sentence_transformers

import json
import yaml
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

# root dir
ROOT= Path(__file__).resolve().parents[1]



class HotpotQACorpusEmbedder:

    def __init__(self, model_name: str, batch_size: int = 32, device: str = "cpu"):

        # load the "BAAI/bge-small-en-v1.5" sentence transformer model from hf
        self.model= SentenceTransformer(model_name, device= device)
        self.batch_size= batch_size


    def load_corpus(self, input_path: Path):
        """
        function to load the JSON corpus and return it
        """

        file_path= Path(input_path)
        
        if not file_path.is_file():
            raise FileNotFoundError(f"Input file not found : {input_path}")
        
        with file_path.open("r", encoding= "utf-8") as file:
            data= json.load(file)

        return data


    def verify_max_seq_length(self, sentences: list):
        """
        Function to check before embedding the sentences on max token exceed limit of the Transformer model 
        """

        max_tokens= self.model.max_seq_length

        candidates= [s for s in sentences if len(s) > max_tokens * 2]

        if len(candidates) == 0:
            print(f"0 out of {len(sentences)} texts exceeds {max_tokens} tokens.")
            return True
        
        
        batch= self.model.tokenize(candidates, padding= False, truncation= False, add_special_tokens= True)
        lengths= [len(ids) for ids in batch["input_ids"]]
        over_limit= sum(1 for length in lengths if length > max_tokens)

        print(f"{over_limit} out of {len(sentences)} texts exceeds {max_tokens} tokens.")
        
        return over_limit == 0


    def encode_texts(self, texts: list):
        """
        Function to encode the numerical vector from the raw texts
        """

        # encode the embedding model
        embeddings= self.model.encode(texts, batch_size= self.batch_size, show_progress_bar= True, normalize_embeddings= True, convert_to_numpy= True)

        return embeddings.astype(np.float32, copy= False)   # sentence embedding vector of size -> (N, 384)


    def save_artifact(self, embeddings: np.array, out_dir: str, filename: str):
        """
        Function to save the embeddings in .npy format into the disk
        """

        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        embeddings_path= out_path / filename

        np.save(embeddings_path, embeddings)
        print(f"Embeddings saved successfully: {embeddings_path}")
        


    def run(self, input_path: Path, text_key: str = "embed_sentence", out_dir: str = "", output_filename: str= ""):
        """
        Function to run the embedding and save the embedding vector in a disk
        """

        # load the corpus JSON file
        corpus= self.load_corpus(input_path)

        # extract text_key from the corpus
        embed_sentences= [elem[text_key] for elem in corpus]

        # verify the Transformer model's max token limit exceed criteria
        is_valid= self.verify_max_seq_length(embed_sentences)

        if not is_valid:
            raise ValueError("Some sentences exceed the model's maximum sequence length.")

        # get the learned embedding vector from the pre-trained model
        embeddings= self.encode_texts(embed_sentences)

        if len(embeddings) != len(embed_sentences):
            raise ValueError("Embedding count does not match corpus count.")

        # save the embeddings to the disk
        self.save_artifact(embeddings, out_dir= out_dir, filename= output_filename)

        print("Embedding is generated and stored successfully.")


def main(config):

    # call embedder
    embedder= HotpotQACorpusEmbedder(model_name= config["embedding"]["model_name"], batch_size= config["embedding"]["batch_size"], device= config["embedding"]["device"])

    embedder.run(input_path= Path(config["dataset"]["input_dir"]) / "train" / "train_corpus.json",
                 out_dir=  Path(config["dataset"]["input_dir"]) / "train",
                 output_filename= "train_embeddings.npy")
        
    embedder.run(input_path= Path(config["dataset"]["input_dir"]) / "validation" / "validation_corpus.json",
                 out_dir= Path(config["dataset"]["input_dir"]) / "validation",
                 output_filename="validation_embeddings.npy")

    print("Embeddings are generated and stored successfully")



if __name__ == "__main__":

    # load Config.yaml file
    with open("./hotpotqa_rag/embedding/Config.yaml", "r") as file:
        config= yaml.safe_load(file) 

    main(config)

    exit(0)



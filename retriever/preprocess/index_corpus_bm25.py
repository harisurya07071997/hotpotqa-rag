import json
import bm25s
import re
import unicodedata
from pathlib import Path
import yaml


class HotpotQABM25CorpusIndexing:

    def __init__(self):

        # initialize BM25 
        self.retriever= bm25s.BM25()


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


    def extract_sentences_from_corpus(self, corpus: dict, text_key: str):
        """
        extract the original sentence from each metadata in the corpus
        """

        documents= []

        for elem in corpus:

            if text_key not in elem:
                continue

            normalized_sentence= self.normalize_text(elem[text_key])

            documents.append(normalized_sentence)

        return documents


    def index_corpus(self, input_path: Path, text_key: str= "sentence", output_dir: str= "", output_file_name: str= ""):
        """
        tokenize, index and store the indexed file in the disk for efficiency
        """

        corpus= self.load_corpus(input_path)

        # normalization: preprocess each sentence and fetch the entire corpus document (no order channge from the corpus)
        documents= self.extract_sentences_from_corpus(corpus, text_key)  

        # tokenization
        tokens= bm25s.tokenize(documents, stopwords="en")

        # corpus indexing
        self.retriever.index(tokens)

        self.save_artifact(output_dir, output_file_name)


    def save_artifact(self, out_dir: str, filename: str):
        """
        Function to save the embeddings in .npy format into the disk
        """

        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        index_path= out_path / filename

        self.retriever.save(index_path)
        print(f"Indexing saved successfully: {index_path}")




def main():

    bm25_index= HotpotQABM25CorpusIndexing()

    bm25_index.index_corpus(input_path= config["dataset"]["train_path"] / "train_corpus.json", 
                            output_dir= config["dataset"]["train_path"], 
                            output_file_name= "train_index_bm25")

    bm25_index.index_corpus(input_path= Path(config["dataset"]["validation_path"]) / "valid_corpus.json", 
                                output_dir= config["dataset"]["validation_path"], 
                                output_file_name= "valid_index_bm25")

    print("BM25 Indexes are generated and stored successfully")
    


if __name__ == "__main__":

    # load Config.yaml file
    with open("./hotpotqa_rag/retriever/Config.yaml", "r") as file:
        config= yaml.safe_load(file) 

    main()

    exit(0)

    
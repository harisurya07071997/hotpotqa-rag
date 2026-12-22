import json
from .llm_client import call_json
from .prompts import build_initial_query_prompt

# 1. load evaluation dataset JSON file
# 2. import prompt file and use the function to build the prompt fromt given input question
# 3. call the LLM API and return the generated sub-question for the given input prompt
# 4. create a csv file and store question_id, question, answer, supporting_facts, candidate model generated response text for each question
# 5. save the resultant csv in the results/ folder



def generate_intitial_subquery(question: str, model_id: str, temperature: float = 0.0):
    """
    function to generate the initial sub-question from the given original multi-hop question
    """

    # question prompt
    input_text_prompt= build_initial_query_prompt(question)

    # generate LLM response
    response= call_json(model_id, input_text_prompt, temperature= temperature)

    try:
        parsed= json.loads(response["content"])
        valid_json= True

    except:
        parsed= None
        valid_json= False

    # remove content from the response
    response.pop("content", None) 

    return {"response": parsed if valid_json else None,
            "valid_json": valid_json,
            **response}

    


def main():

    print(generate_intitial_subquery("What government position was held by the woman who portrayed Corliss Archer in the film Kiss and Tell?", 
                                     model_id="deepseek/deepseek-v4.1-flash-1214"))

    return


if __name__ == "__main__":

    corpus_path= "hotpotqa_rag/llm/model_evaluation/evaluation_dataset.json"
    with open(corpus_path, "r", encoding= "utf-8") as file:
        question_corpus= json.load(file)

    main()
    exit(0)


   
import os
import time
from dotenv import load_dotenv
from openai import OpenAI

# load .env file
load_dotenv()


client= OpenAI(
    api_key= os.environ["OPENROUTER_API_KEY"],
    base_url= "https://openrouter.ai/api/v1"
)


MODEL_RATES_PER_1M= {"qwen/qwen3.8-max-0902": (2.00, 6.00),
                     "deepseek/deepseek-v4.1-flash-1214": (0.034, 0.46),
                     "z-ai/glm-5.4": (1.20, 4)}


def estimated_cost_usd(model_id: str, input_tokens: int, output_tokens: int):
    """
    function to find the estimated total cost per request in USD
    """

    if input_tokens is None or output_tokens is None:
        return None

    rates= MODEL_RATES_PER_1M.get(model_id)
    if rates is None:
        return None

    in_token_rate, out_token_rate= rates

    cost= (input_tokens / 1000000) * in_token_rate + (output_tokens / 1000000) * out_token_rate 
    
    return round(cost, 6)


def call_json(model_id: str, prompt: str, temperature: float = 0.0):
    """
    function to call the LLM api and generate the text for the given prompt
    """

    start= time.perf_counter()
    reply= client.chat.completions.create(
        model= model_id,
        messages= [{"role": "user", "content": prompt}],
        temperature= temperature,
        response_format= {"type": "json_object"}
    )

    latency_ms= round((time.perf_counter() - start) * 1000, 1)

    usage= reply.usage
    input_tokens= usage.prompt_tokens if usage else None
    output_tokens= usage.completion_tokens if usage else None

    return {
        "content" : reply.choices[0].message.content or "",
        "latency_ms": latency_ms,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": estimated_cost_usd(model_id, input_tokens, output_tokens)
    }
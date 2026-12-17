from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()

model = init_chat_model("gemini-3.5-flash-lite", model_provider="google_genai")

tokens = {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}


def count_tokens(response):
    usage = response.usage_metadata
    tokens["input_tokens"] += usage["input_tokens"]
    tokens["output_tokens"] += usage["output_tokens"]
    if "output_token_details" in usage and "reasoning" in usage["output_token_details"]:
        tokens["reasoning_tokens"] += usage["output_token_details"]["reasoning"]


def ask(prompt):
    response = model.invoke(prompt)
    count_tokens(response)
    return response.content


text = input("Paste the text you are studying:\n")

key_points = ask("Summarize this text in 5 short bullet points:\n\n" + text)
questions = ask("Write 3 exam questions with answers based on these key points:\n\n" + key_points)

print("\nKey points:\n" + key_points)
print("\nExam questions:\n" + questions)
print("\nTokens used:", tokens)

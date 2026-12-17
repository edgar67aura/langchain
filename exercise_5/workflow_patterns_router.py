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


question = input("Ask the university secretary: ")

category = ask("Classify this question as enrollment, exams or general. Answer with one word only:\n\n" + question)
category = category.strip().lower()

if "enrollment" in category:
    answer = ask("You work in the enrollment office of a university. Answer politely.\n\n" + question)
elif "exams" in category:
    answer = ask("You work in the exams office of a university. Answer briefly and explain the steps to follow.\n\n" + question)
else:
    answer = ask("You are a friendly university assistant.\n\n" + question)

print("\nRouter decision:", category)
print("\n" + answer)
print("\nTokens used:", tokens)

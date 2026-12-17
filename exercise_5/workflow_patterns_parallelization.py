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


email = input("Paste the email you want to review:\n")

prompts = [
    "Describe the tone of this email in 3 lines:\n\n" + email,
    "List the grammar and spelling mistakes of this email:\n\n" + email,
    "Say if the message of this email is clear and what is missing:\n\n" + email,
]

responses = model.batch(prompts)

for response in responses:
    count_tokens(response)

tone = responses[0].content
grammar = responses[1].content
clarity = responses[2].content

final_prompt = (
    "Write a short feedback for the author of an email using these three reviews.\n\n"
    "Tone:\n" + tone + "\n\n"
    "Grammar:\n" + grammar + "\n\n"
    "Clarity:\n" + clarity
)
final_response = model.invoke(final_prompt)
count_tokens(final_response)

print("\n" + final_response.content)
print("\nTokens used:", tokens)

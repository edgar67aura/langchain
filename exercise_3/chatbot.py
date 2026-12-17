from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv()

model = init_chat_model("gemini-3.5-flash-lite", model_provider="google_genai")

history = [SystemMessage(content="You are a helpful assistant.")]

print("Chatbot ready. Type 'exit' to quit.")

while True:
    user_input = input("You: ")
    if user_input == "exit":
        break
    history.append(HumanMessage(content=user_input))
    response = model.invoke(history)
    history.append(response)
    print("Bot:", response.text)
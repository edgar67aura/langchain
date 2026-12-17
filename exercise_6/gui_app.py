import streamlit as st
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

load_dotenv()

model = init_chat_model("gemini-3.5-flash-lite", model_provider="google_genai")

st.title("Study assistant")

if "history" not in st.session_state:
    st.session_state.history = [SystemMessage(content="You are a friendly study assistant.")]
    st.session_state.tokens = {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}

history = st.session_state.history
tokens = st.session_state.tokens


def call_model(messages):
    response = model.invoke(messages)
    usage = response.usage_metadata
    tokens["input_tokens"] += usage["input_tokens"]
    tokens["output_tokens"] += usage["output_tokens"]
    if "output_token_details" in usage and "reasoning" in usage["output_token_details"]:
        tokens["reasoning_tokens"] += usage["output_token_details"]["reasoning"]
    return response


for message in history:
    if isinstance(message, HumanMessage):
        st.chat_message("user").write(message.content)
    elif isinstance(message, AIMessage):
        st.chat_message("assistant").write(message.content)

user_input = st.chat_input("Ask something or request a quiz")

if user_input:
    st.chat_message("user").write(user_input)
    history.append(HumanMessage(content=user_input))

    router_prompt = "Does this message ask for a quiz or exercises about a topic? Answer only yes or no.\n\n" + user_input
    wants_quiz = call_model(router_prompt).content

    if "yes" in wants_quiz.lower():
        key_points = call_model("Write 5 short key points about the topic of this request:\n\n" + user_input).content
        reply = call_model("Write 3 quiz questions with the answers at the end, based on these key points:\n\n" + key_points).content
        history.append(AIMessage(content=reply))
    else:
        response = call_model(history)
        reply = response.content
        history.append(response)

    st.chat_message("assistant").write(reply)

st.sidebar.header("Token usage")
st.sidebar.write(tokens)

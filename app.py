import streamlit as st
import os

from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    SystemMessage,
    ToolMessage
)


# Load environment variables
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")


# Streamlit configuration
st.set_page_config(
    page_title="Engineering AI Assistant",
    page_icon="🎓"
)

st.title("🎓 Engineering AI Assistant")

st.write("Your AI-powered engineering tutor.")


# Check API keys
if not GROQ_API_KEY or not TAVILY_API_KEY:
    st.error("API keys are missing. Check your .env file.")
    st.stop()


# Initialize Groq
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
    api_key=GROQ_API_KEY
)


# Initialize Tavily
search_tool = TavilySearch(
    max_results=3,
    tavily_api_key=TAVILY_API_KEY
)


# Bind tools to LLM
llm_with_tools = llm.bind_tools([search_tool])


# System instructions
SYSTEM_PROMPT = """
You are an expert Engineering AI Tutor.

Answer questions related to:

1. Computer Science Engineering
2. Artificial Intelligence
3. Computer Networks
4. Operating Systems
5. Database Management Systems
6. Mechanical Engineering
7. Civil Engineering
8. Electrical Engineering
9. Electronics Engineering
10. Programming and Mathematics.

Instructions:

- Explain concepts in simple language.
- Give examples.
- Explain step by step.
- Use headings and bullet points.
- Provide programming examples when required.
- Use internet search when current or external
  information is needed.
- Give accurate answers suitable for engineering students.
"""


# Manual agent execution
def run_agent(chat_history):

    messages = [
        SystemMessage(content=SYSTEM_PROMPT)
    ] + chat_history

    # Maximum 3 tool-execution rounds
    for _ in range(3):

        response = llm_with_tools.invoke(messages)

        messages.append(response)

        # Check whether the model requested a tool
        if not response.tool_calls:
            return response.content

        # Execute requested tools
        for tool_call in response.tool_calls:

            if tool_call["name"] == search_tool.name:

                result = search_tool.invoke(
                    tool_call["args"]
                )

                messages.append(
                    ToolMessage(
                        content=str(result),
                        tool_call_id=tool_call["id"]
                    )
                )

            else:
                messages.append(
                    ToolMessage(
                        content="Unknown tool.",
                        tool_call_id=tool_call["id"]
                    )
                )

    # Final response after tool execution
    final_response = llm.invoke(messages)

    return final_response.content


# Initialize conversation history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# Display previous conversation
for message in st.session_state.chat_history:

    if isinstance(message, HumanMessage):
        with st.chat_message("user"):
            st.markdown(message.content)

    elif isinstance(message, AIMessage):
        with st.chat_message("assistant"):
            st.markdown(message.content)


# Chat input
question = st.chat_input("Ask your engineering question...")


if question:

    # Display user question
    with st.chat_message("user"):
        st.markdown(question)

    st.session_state.chat_history.append(
        HumanMessage(content=question)
    )

    # Generate response
    with st.chat_message("assistant"):

        with st.spinner("AI is thinking..."):

            try:

                answer = run_agent(
                    st.session_state.chat_history
                )

                st.markdown(answer)

                st.session_state.chat_history.append(
                    AIMessage(content=answer)
                )

            except Exception as e:

                st.error(f"Error: {e}")


# Sidebar
with st.sidebar:

    st.title("Engineering AI")

    st.write("AI-powered engineering learning assistant.")

    st.divider()

    st.subheader("Features")

    st.write("✅ AI-powered answers")
    st.write("✅ Internet search")
    st.write("✅ Multiple engineering subjects")
    st.write("✅ Chat history")

    if st.button("Clear Chat"):

        st.session_state.chat_history = []

        st.rerun()

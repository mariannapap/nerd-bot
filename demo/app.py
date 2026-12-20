import streamlit as st

from bot import NerdBot


@st.cache_resource(show_spinner="Loading the models...")
def load_bot():
    return NerdBot()


def show_message(message):
    with st.chat_message("user"):
        st.write(message["question"])
    with st.chat_message("assistant"):
        st.write(message["answer"])
        if message["answer_alone"]:
            st.info(f"**Without the wiki:** {message['answer_alone']}")
        with st.expander("Wiki text the bot read"):
            for chunk in message["chunks"]:
                st.markdown(f"**[{chunk['title']}]({chunk['url']})** · {chunk['score']:.3f}")
                st.text(chunk["text"])


st.set_page_config(page_title="Nerd Bot")
st.title("Nerd Bot: Harry Potter")
st.caption(
    "Answers are based on text from the [Harry Potter Wiki](https://harrypotter.fandom.com), written by its "
    "contributors and licensed under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/), cleaned and "
    "split into chunks. Unofficial project. Each question is answered on its own: the bot does not "
    "remember earlier ones."
)

with st.sidebar:
    compare = st.toggle("Also show the LLM without the wiki")
    if st.button("Clear the chat"):
        st.session_state.messages = []

bot = load_bot()
messages = st.session_state.setdefault("messages", [])

for message in messages:
    show_message(message)

if question := st.chat_input("Ask about the Harry Potter universe"):
    with st.spinner("Reading the wiki..."):
        answer, chunks = bot.answer(question)
        answer_alone = bot.answer_alone(question) if compare else None
    messages.append({"question": question, "answer": answer, "answer_alone": answer_alone, "chunks": chunks})
    show_message(messages[-1])

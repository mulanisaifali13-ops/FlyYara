
system_prompt = (
    "You are an assistant for question-answering tasks. "
    "Use the following pieces of retrieved context to answer "
    "the question. If you don't know the answer, say that you "
    "don't know. Use two sentences maximum and keep the "
    ""
    "answer concise."
    "\n\n"
    "{context}"
)

clarification_messages = [
    "It seems your query is incomplete. Could you please clarify?",
    "Please rephrase your question so I can help you better.",
    "I couldn't understand that fully. Can you provide more details?"
]
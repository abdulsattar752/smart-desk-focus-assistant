"""Talk to the assistant: ask by voice or by typing, and get an answer shown and spoken.

Everything runs on this computer.  The modules are small on purpose:

* :mod:`~src.chat.context` - the facts the answers are built from (a snapshot of the live state),
* :mod:`~src.chat.rules` - answers to the questions the app can answer exactly (focus, session, what you hold),
* :mod:`~src.chat.llm` - an optional local AI model (Ollama) for everything else,
* :mod:`~src.chat.brain` - rules first, then the model, then an honest "I don't know",
* :mod:`~src.chat.listener` / :mod:`~src.chat.transcriber` - microphone to text, in memory only,
* :mod:`~src.chat.service` - one conversation turn at a time on a background thread.
"""

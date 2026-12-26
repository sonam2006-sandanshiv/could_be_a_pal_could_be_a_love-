# AI Pal — first building block

We are starting with memory because a companion that grows over time needs a
reliable place to keep what you share.

## Agreed behavior

- The pal may save details it judges important from things you shared.
- It should tell you when it saves a memory.
- It should treat interpretations as guesses, not facts you stated.
- You s hould be able to review, correct, search, and delete memories.

## Current structure

`brain.py` provides attention, working-memory context, relevant recall, and
memory consolidation. `memory.py` stores memories in SQLite. `llm_client.py`
sends requests to the OpenAI Responses API using Python's built-in HTTP tools.
`pal.py` joins them: it loads recent conversation history, asks the model for a
reply and candidate memories, and reports any new memory it saves. The API request
shape follows the [OpenAI Responses API quickstart](https://platform.openai.com/docs/quickstart).

The project has no Python package dependencies. To connect a model:

```powershell
Copy-Item .env.example .env
```

Edit `.env` and fill in `OPENAI_API_KEY` plus a model your account can use.
Keep `.env` private. Then start the pal:

```powershell
python pal.py
```

Use `/memories` to review saved details, `/forget ID` to delete one, and
`/quit` to exit. The database and recent conversation history are stored on
this computer in `pal_memory.sqlite3` and `conversation.json`.

## Next steps

1. Improve memory matching so the pal retrieves relevant memories instead of
   sending a small recent set each time.
2. Add a chat interface.
3. Tune its warm, emotionally perceptive style while keeping it honest about
   being an AI and about uncertainty.

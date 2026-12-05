import os, sqlite3
from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel
from huggingface_hub import InferenceClient

load_dotenv()

app = FastAPI(title="AURA AI")
client = InferenceClient(api_key=os.environ["HF_TOKEN"])
MODEL = "Qwen/Qwen2.5-72B-Instruct"

SYSTEM = """You are AURA AI, a professional personal assistant for studies and daily planning.
Reply in the language the user writes in: Tamil, English, or Tanglish.
Never claim to have saved anything; saving happens only when the user approves it in the app."""

db = sqlite3.connect("aura.db", check_same_thread=False)
db.execute("CREATE TABLE IF NOT EXISTS memories(id INTEGER PRIMARY KEY, text TEXT)")

class Msg(BaseModel):
    role: str
    content: str

class ChatReq(BaseModel):
    messages: list[Msg]

class MemReq(BaseModel):
    text: str

@app.post("/chat")
def chat(req: ChatReq):
    mems = [r[0] for r in db.execute("SELECT text FROM memories")]
    system = SYSTEM
    if mems:
        system += "\nApproved user memories:\n- " + "\n- ".join(mems)
    out = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": system}] + [m.model_dump() for m in req.messages],
        max_tokens=500,
    )
    return {"reply": out.choices[0].message.content}

@app.post("/memory")
def save_memory(m: MemReq):
    cur = db.execute("INSERT INTO memories(text) VALUES (?)", (m.text,))
    db.commit()
    return {"id": cur.lastrowid}

@app.get("/memory")
def list_memory():
    return [{"id": i, "text": t} for i, t in db.execute("SELECT id, text FROM memories")]

@app.delete("/memory/{mem_id}")
def delete_memory(mem_id: int):
    db.execute("DELETE FROM memories WHERE id = ?", (mem_id,))
    db.commit()
    return {"deleted": mem_id}

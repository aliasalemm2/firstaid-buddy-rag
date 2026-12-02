import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
for m in client.models.list().data:
    print(m.id)
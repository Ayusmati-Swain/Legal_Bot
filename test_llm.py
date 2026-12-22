import time
from google import genai
from google.genai import types
import config

client = genai.Client(
    api_key=config.GEMINI_API_KEY,
    http_options=types.HttpOptions(timeout=20_000),
)

for model in config.LLM_MODELS:
    print(f"\nTesting {model} ...")
    start = time.time()
    try:
        response = client.models.generate_content(
            model=model, contents="Say hello in 3 words."
        )
        print("   Answer:", response.text)
    except Exception as error:
        print("   Failed:", str(error)[:120])
    print(f"   Time taken: {time.time() - start:.1f} seconds")
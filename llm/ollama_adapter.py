
import os
import aiohttp
from aiohttp import web

OLLAMA_URL = os.getenv(
    "OLLAMA_URL",
    "http://host.docker.internal:11434"
)
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")


async def health(request):
    return web.json_response({"status": "ok"})


async def chat(request):
    data = await request.json()

    prompt = data.get("prompt") or data.get("input")
    if not prompt:
        return web.json_response(
            {"error": "Missing prompt"}, status=400
        )

    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "num_predict": data.get("max_tokens", 512)
        }
    }

    async with aiohttp.ClientSession() as session:
        async with session.post(
            f"{OLLAMA_URL}/api/generate",
            json=payload
        ) as response:
            result = await response.json()

            if response.status != 200:
                return web.json_response(
                    result, status=response.status
                )

    return web.json_response({
        "output": result.get("response", ""),
        "meta": {
            "model": OLLAMA_MODEL,
            "total_duration": result.get("total_duration"),
            "prompt_eval_count": result.get("prompt_eval_count"),
            "eval_count": result.get("eval_count")
        }
    })


app = web.Application()
app.router.add_get("/health", health)
app.router.add_post("/chat", chat)

if __name__ == "__main__":
    web.run_app(app, host="0.0.0.0", port=8000)

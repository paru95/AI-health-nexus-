import os
import io
import base64
import PIL.Image
from fastapi import FastAPI, Form, UploadFile, File
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

# Use the 2026 standard Google GenAI SDK
from google import genai
from openai import OpenAI

load_dotenv()
app = FastAPI()

# CORS for your index.html
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize API Keys
GEMINI_KEY = os.getenv("GEMINI_API_KEY")
OPENAI_KEY = os.getenv("OPENAI_API_KEY")

# 2026 Client Initialization
gemini_client = genai.Client(api_key=GEMINI_KEY) if GEMINI_KEY else None
openai_client = OpenAI(api_key=OPENAI_KEY) if OPENAI_KEY else None

@app.post("/diagnose")
async def diagnose(
    symptoms: str = Form("Describe symptoms"),
    image: UploadFile = File(None),
    ai_tool: str = Form("gemini")
):
    # ================= 1. GEMINI LOGIC (2026 Standard) =================
    if ai_tool == "gemini":
        async def stream_gemini():
            if not gemini_client:
                yield "⚠️ Error: Gemini API Key missing."
                return
            
            try:
                # 2026 Models: gemini-2.5-flash (Balanced), gemini-2.5-pro (Advanced)
                contents = [symptoms]
                if image and image.filename:
                    img_data = await image.read()
                    contents.append(PIL.Image.open(io.BytesIO(img_data)))

                # Using .aio for asynchronous streaming
                async for chunk in await gemini_client.aio.models.generate_content_stream(
                    model="gemini-2.5-flash",
                    contents=contents
                ):
                    if chunk.text:
                        yield chunk.text
            except Exception as e:
                yield f"⚠️ Gemini Error: {str(e)}"

        return StreamingResponse(stream_gemini(), media_type="text/plain")

    # ================= 2. OPENAI LOGIC =================
    elif ai_tool == "openai":
        async def stream_openai():
            if not openai_client:
                yield "⚠️ Error: OpenAI API Key missing."
                return
            try:
                msg_content = [{"type": "text", "text": symptoms}]
                if image and image.filename:
                    img_bytes = await image.read()
                    b64 = base64.b64encode(img_bytes).decode("utf-8")
                    msg_content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})

                stream = openai_client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": msg_content}],
                    stream=True
                )
                for chunk in stream:
                    if chunk.choices[0].delta.content:
                        yield chunk.choices[0].delta.content
            except Exception as e:
                yield f"⚠️ OpenAI Error: {str(e)}"

        return StreamingResponse(stream_openai(), media_type="text/plain")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
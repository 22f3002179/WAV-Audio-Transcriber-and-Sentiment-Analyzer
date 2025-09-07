from fastapi import FastAPI
from fastapi.responses import FileResponse
from app.routes import router   

app = FastAPI(title="WAV Audio Transcriber and Response Evaluator")


app.include_router(router)


@app.get("/")
def read_index():
    return FileResponse("frontend/index.html")

#uvicorn app.main:app --reload
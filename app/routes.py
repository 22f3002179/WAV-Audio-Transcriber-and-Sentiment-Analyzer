from fastapi import APIRouter, UploadFile, File, HTTPException
import numpy as np
import wave
import io
from scipy.signal import resample
import whisper
from app.evaluator import analyze_text

router = APIRouter()

TARGET_SAMPLE_RATE = 16000
model = whisper.load_model("base")

@router.post("/upload-audio")
async def upload_audio(file: UploadFile = File(...)):
    if file.content_type != "audio/wav":
        raise HTTPException(status_code=400, detail="Only .wav files are supported")

    try:
        contents = await file.read()
        audio_buffer = io.BytesIO(contents)

        with wave.open(audio_buffer, 'rb') as wav_file:
            sample_rate = wav_file.getframerate()
            channels = wav_file.getnchannels()
            if channels != 1:
                raise HTTPException(status_code=400, detail=f"Only mono audio is supported, found {channels} channels")

            frames = wav_file.readframes(wav_file.getnframes())
            audio_np = np.frombuffer(frames, dtype=np.int16)

        if sample_rate != TARGET_SAMPLE_RATE:
            num_samples = int(len(audio_np) * TARGET_SAMPLE_RATE / sample_rate)
            audio_np = resample(audio_np, num_samples).astype(np.int16)
            sample_rate = TARGET_SAMPLE_RATE

        audio_float = audio_np.astype(np.float32) / 32768.0
        result = model.transcribe(audio_float, fp16=False, language='en')
        transcription = result["text"]

        if not transcription.strip():
            raise HTTPException(status_code=400, detail="No speech detected in audio.")

        analyze = analyze_text(transcription)
        print(analyze)

        return {
            "message": "WAV file received, verified, resampled, and transcribed",
            "sample_rate": sample_rate,
            "channels": channels,
            "transcription": transcription,
            "analyze": analyze
        }

    except wave.Error:
        raise HTTPException(status_code=400, detail="Invalid WAV file")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal error: {str(e)}")




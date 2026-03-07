import requests
import torch
from transformers import pipeline
import gradio as gr


# User uploads a file → Gradio saves it locally → passes the filepath to your function → Whisper processes it
def transcript_audio(audiofile_path):
    pipe=pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-tiny.en",
        chunk_length_s=30
    )

    result = pipe(audiofile_path, batch_size=8)["text"]
    # print(result)
    return result

audio_input=gr.Audio(sources="upload", type="filepath")
output=gr.Textbox()

interface=gr.Interface(
    fn=transcript_audio,
    inputs=audio_input,
    outputs=output,
    title="Audio Transcription App",
    description="Upload the audio file"
)
interface.launch(server_port=5000)
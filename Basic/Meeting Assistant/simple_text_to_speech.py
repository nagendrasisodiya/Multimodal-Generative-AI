import torch
from transformers import pipeline
import os
os.environ["PATH"] += os.pathsep + r"D:\Functional\ffmpeg-8.0.1-essentials_build\bin"


pipe=pipeline(
"automatic-speech-recognition",
    model="openai/whisper-tiny.en",
    chunk_length_s=30
)

# path to the audio file
sample="D:\WrokSpace\GEN-AI\Multimodal-Generative-AI\Basic\story_op.mp3"

prediction = pipe(sample, batch_size=8)["text"]
print(prediction)


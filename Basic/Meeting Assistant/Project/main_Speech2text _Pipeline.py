import gradio as gr
from transformers import pipeline

from llm_model import *
from transcript_cleanup import *


# Speech-to-text pipeline
def transcript_audio(audio_file):
    try:
        pipe = pipeline(
            "automatic-speech-recognition",
            model="openai/whisper-medium",
            chunk_length_s=30
        )

        raw_transcript=pipe(audio_file, batch_size=8)["text"]

        ascii_transcript=remove_non_ascii(raw_transcript)

        adjusted_transcript=product_assistant(ascii_transcript)


        result = chain.invoke(adjusted_transcript)
        print(result)
    # Write the result to a file for downloading
        output_file="meeting_minutes.txt"
        with open(output_file, "w")as file:
            file.write(result)

        return result, output_file
    except Exception as e:
        print(f"ERROR: {e}")
        return f"Error occurred: {str(e)}", None




#######------------- Gradio Interface-------------#######
audio_input=gr.Audio(sources="upload", type="filepath", label="upload audio file here...")
output_text=gr.Textbox(label="Meeting transcript")
download_file=gr.File(label="download the genrated file here")

interface=gr.Interface(
    fn=transcript_audio,
    inputs=audio_input,
    outputs=[output_text, download_file],
    title="AI Meeting Assistant",
)

interface.launch(server_port=8000)


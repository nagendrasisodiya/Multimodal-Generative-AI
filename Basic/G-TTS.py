import os

from dotenv import load_dotenv
from gtts import gTTS
from ibm_watsonx_ai import Credentials, APIClient
from ibm_watsonx_ai.foundation_models import ModelInference
from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams



load_dotenv(dotenv_path=r"D:\WrokSpace\GEN-AI\Multimodal-Generative-AI\.env")

credentials=Credentials(
    url='https://eu-de.ml.cloud.ibm.com',
    api_key=os.getenv("WATSONX_API_KEY")
)

client=APIClient(credentials)

# print(client.foundation_models.TextModels.show())

model_id = 'mistralai/mistral-medium-2505'
params={
    GenParams.DECODING_METHOD:"greedy",
    GenParams.MAX_NEW_TOKENS:1000
}
model=ModelInference(
    model_id=model_id,
    credentials=credentials,
    project_id=os.getenv("WATSONX_PROJECT_ID"),
    params=params
)


def generate_story(topic):
    prompt = f"""Write an engaging and educational story about {topic} for beginners. 
              Use simple and clear language to explain basic concepts. 
              Include interesting facts and keep it friendly and encouraging. 
              The story should be around 200-300 words and end with a brief summary of what we learned. 
              Make it perfect for someone just starting to learn about this topic."""
    response=model.generate_text(prompt=prompt)
    return response

topic="life of donkey"
story=generate_story(topic)
# print(story)


# converting story to speech
# Initialize text-to-speech with the generated story
tts=gTTS(story)
tts.save("story_op.mp3")

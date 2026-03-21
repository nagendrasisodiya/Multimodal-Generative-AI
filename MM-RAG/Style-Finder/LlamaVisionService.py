from dotenv import load_dotenv
from ibm_watsonx_ai import Credentials, APIClient
from ibm_watsonx_ai.foundation_models import ModelInference
from ibm_watsonx_ai.foundation_models.schema import TextChatParameters
from sympy.physics.vector.printing import params

load_dotenv(dotenv_path=r'D:\WrokSpace\GEN-AI\Multimodal-Generative-AI\.env')
class LlamaVisionService:
    def __init__(self,
                 model_id, project_id, api_key,
                 url="https://eu-de.ml.cloud.ibm.com",
                 temperature=0.2, top_p=0.6, max_tokens=2000):

        credentials=Credentials(
            url=url,
            api_key=api_key
        )
        self.client=APIClient(credentials)

        params=TextChatParameters(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens
        )
        self.model=ModelInference(
            model_id=model_id,
            credentials=credentials,
            project_id=project_id,
            params=params
        )

    def generate_response(self, encoded_img, prompt):
        try:
            message=[
                {
                    "role":"user",
                    "content":[
                        {
                            "type":"text",
                            "text":prompt
                        },{
                            "type":"image_url",
                            "image_url": {
                                "url": "data:image/jpeg;base64," + encoded_img,
                            }
                        }
                    ]
                }
            ]
            response=self.model.chat(messages=message)
            content=response['choices'][0]['message']['content']

            return content
        except Exception as e:
            return f"error in generating model response: {e}"

    def generate_fashion_response(self, user_img_base64, matched_row, all_items, similarity_score, threshold=0.8):
        # Generate a simpler list of items with prices and links
        items_list = []
        for _, row in all_items.iterrows():
            item_str = f"{row['Item Name']} (${row['Price']}): {row['Link']}"
            items_list.append(item_str)

        items_description = "\n".join([f"- {item}" for item in items_list])
        if similarity_score>=threshold:
            assistant_prompt = (
                f"You're conducting a professional retail catalog analysis. "
                f"This image shows standard clothing items available in department stores. "
                f"Focus exclusively on professional fashion analysis for a clothing retailer. "
                f"ITEM DETAILS (always include this section in your response):\n{items_description}\n\n"
                "Please:\n"
                "1. Identify and describe the clothing items objectively (colors, patterns, materials)\n"
                "2. Categorize the overall style (business, casual, etc.)\n"
                "3. Include the ITEM DETAILS section at the end\n\n"
                "This is for a professional retail catalog. Use formal, clinical language."
            )
        else:
            assistant_prompt = (
                f"You're conducting a professional retail catalog analysis. "
                f"This image shows standard clothing items available in department stores. "
                f"Focus exclusively on professional fashion analysis for a clothing retailer. "
                f"SIMILAR ITEMS (always include this section in your response):\n{items_description}\n\n"
                "Please:\n"
                "1. Note these are similar but not exact items\n"
                "2. Identify clothing elements objectively (colors, patterns, materials)\n"
                "3. Include the SIMILAR ITEMS section at the end\n\n"
                "This is for a professional retail catalog. Use formal, clinical language."
            )

        response=self.generate_response(user_img_base64, assistant_prompt)
        if len(response)<100:
            print("response appears incomplete creating basic response")
            section_header = "ITEM DETAILS:" if similarity_score >= threshold else "SIMILAR ITEMS:"
            response = f"# Fashion Analysis\n\nThis outfit features a collection of carefully coordinated pieces.\n\n{section_header}\n{items_description}"
        elif "ITEM DETAILS:" not in response and "SIMILAR ITEMS:" not in response:
            print("Item details section missing from response")
            section_header = "ITEM DETAILS:" if similarity_score >= threshold else "SIMILAR ITEMS:"
            response += f"\n\n{section_header}\n{items_description}"

        return response
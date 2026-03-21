import os
from tempfile import NamedTemporaryFile

import gradio as gr
import pandas as pd
from dotenv import load_dotenv
from gradio.themes.builder_app import themes
from sympy.codegen.ast import none

from image_processor import ImageProcessor
from LlamaVisionService import LlamaVisionService
from utility_function import get_all_items_for_image, format_alternatives_response

load_dotenv(dotenv_path=r'D:\WrokSpace\GEN-AI\Multimodal-Generative-AI\.env')

class StyleFinderApp:
    def __init__(self, dataset_path):
        if not os.path.exists(dataset_path):
            raise FileNotFoundError(f"dataset file not found")

        self.data=pd.read_pickle(dataset_path)
        if self.data.empty:
            raise ValueError("loaded dataset is empty")

        self.image_processor = ImageProcessor()

        self.llm_service = LlamaVisionService(
            model_id="meta-llama/llama-3-2-90b-vision-instruct",
            project_id=os.getenv("WATSONX_PROJECT_ID"),
            api_key=os.getenv("WATSONX_API_KEY")
        )

    def process_image(self, image):
        # saving image temporally
        if not isinstance(image, str):
            temp_file=NamedTemporaryFile(delete=False, suffix=".jpg")
            img_path=temp_file.file.name
            image.save(img_path)
        else:
            img_path=image

        # step-1 encode img
        user_encoding=self.image_processor.encode_img(img_path, is_url=False)
        if user_encoding['vector'] is None:
            return "Error: unable to process the image. try another one"

        # step-2 find closest match
        closest_row, similarity_score=self.image_processor.find_closest_match(user_encoding['vector'], self.data)
        if closest_row is None:
            return "Error: unable to match item"

        # step-3 get all related items
        all_items=get_all_items_for_image(closest_row['Image URL'], self.data)
        if all_items is None:
            return "Error: no item found for matched image"

        llm_response=self.llm_service.generate_fashion_response(
            user_img_base64=user_encoding['base64'],
            matched_row=closest_row,
            all_items=all_items,
            similarity_score=similarity_score,
        )
        # Clean up temporary file
        if not isinstance(image, str):
            try:
                os.unlink(img_path)
            except:
                pass

        return llm_response


def gradio_interface(app):
        with gr.Blocks(theme=gr.themes.Soft(), title="fashion style analyzer") as demo:
            gr.Markdown(
                """
                    # Fashion Style Analyzer
                    Upload an image to analyze fashion elements and get detailed information about the items.
                    This application combines computer vision, vector similarity, and large language models 
                    to provide detailed fashion analysis.
                """
            )
            with gr.Row():
                with gr.Column(scale=1):
                    # Image input component
                    image_input = gr.Image(
                        type="pil",
                        label="Upload Fashion Image"
                    )

                    # Submit button
                    submit_btn = gr.Button("Analyze Style", variant="primary")

                    # Status indicator
                    status = gr.Markdown("Ready to analyze.")

                with gr.Column(scale=2):
                    # Output markdown component for displaying analysis results
                    output = gr.Markdown(
                        label="Style Analysis Results",
                        height=700
                    )

            submit_btn.click(
                fn=lambda: "Analyzing image... This may take a few moments.",
                inputs=None,
                outputs=status
            ).then(
                fn=app.process_image,
                inputs=[image_input],
                outputs=output
            ).then(
                fn=lambda: "Analysis complete!",
                inputs=None,
                outputs=status
            )
        return demo

if __name__ == "__main__":
    try:
        app = StyleFinderApp("swift-style-embeddings.pkl")

        demo = gradio_interface(app)

        # Launch the Gradio interface
        demo.launch(
            server_name="127.0.0.1",
            server_port=5000,
            share=True  # Set to False if you don't want to create a public link
        )
    except Exception as e:
        print(f"Error starting the application: {str(e)}")
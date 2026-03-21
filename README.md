# Multimodal Generative AI Projects

This repository contains a collection of projects and experiments centered around Multimodal Generative AI, including Fashion Style Analysis, Meeting Assistants, and Image Captioning systems.

## 🌟 Overview

The project is structured into three main modules:
1.  **MM-RAG (Multimodal Retrieval-Augmented Generation):**
    -   **Style-Finder:** A fashion style analyzer that uses computer vision (ResNet50) for vector similarity search and Large Language Models (Llama 3.2 Vision) to provide detailed fashion analysis and product recommendations.
2.  **Meeting Assistant:**
    -   Tools for speech-to-text transcription (OpenAI Whisper) and automated meeting minutes generation using LLMs.
3.  **Image Captioning System:**
    -   Basic and advanced image captioning using Llama Vision and IBM Watsonx.ai models.

## 🛠️ Stack & Requirements

### Tech Stack
-   **Language:** Python 3.11 - 3.12
-   **Package Manager:** Poetry
-   **Frameworks/Libraries:**
    -   **AI/ML:** `torch`, `torchvision`, `transformers`, `scikit-learn`
    -   **LLM Integration:** `ibm-watsonx-ai`, `langchain`, `langchain-ibm`
    -   **UI:** `gradio`
    -   **Data Handling:** `pandas`, `pillow`, `numpy`

### Requirements
-   Python 3.11 or 3.12
-   Poetry (for dependency management)
-   IBM Watsonx.ai Account (for LLM services)
-   FFmpeg (required for `gtts` and audio processing)

## 🚀 Setup & Installation

1.  **Clone the repository:**
    ```bash
    git clone <repository-url>
    cd Multimodal-Generative-AI
    ```

2.  **Install dependencies using Poetry:**
    ```bash
    poetry install
    ```

3.  **Configure Environment Variables:**
    Create a `.env` file in the root directory with the following variables:
    ```env
    WATSONX_API_KEY=your_ibm_cloud_api_key
    WATSONX_PROJECT_ID=your_watsonx_project_id
    ```

## 🏃 Running the Applications

### Fashion Style Finder (Style-Finder)
Analyzes an uploaded image to identify fashion items and suggest similar products.
```bash
poetry run python MM-RAG/Style-Finder/StyleFinderApp.py
```
-   **Interface:** Gradio (Default: `http://127.0.0.1:5000`)
-   **Entry Point:** `MM-RAG/Style-Finder/StyleFinderApp.py`

### AI Meeting Assistant
Transcribes audio files and generates meeting minutes.
```bash
poetry run python "Basic/Meeting Assistant/Project/main_Speech2text _Pipeline.py"
```
-   **Interface:** Gradio (Default: `http://127.0.0.1:8000`)
-   **Entry Point:** `Basic/Meeting Assistant/Project/main_Speech2text _Pipeline.py`

### Image Captioning
Basic image captioning script using Llama Vision.
```bash
poetry run python "Image Captioning System/basic_captioning_with_llama.py"
```

## 📂 Project Structure

```text
.
├── Basic/
│   ├── Meeting Assistant/
│   │   ├── Project/
│   │   │   ├── main_Speech2text _Pipeline.py  # Meeting Assistant Entry Point
│   │   │   ├── llm_model.py
│   │   │   └── transcript_cleanup.py
│   │   └── audio-transcription-app.py
│   └── G-TTS.py                          # Google Text-to-Speech example
├── Image Captioning System/
│   ├── basic_captioning_with_llama.py    # Llama Vision captioning
│   └── img_captioning_with_watsonx.py    # Watsonx.ai captioning
├── MM-RAG/
│   └── Style-Finder/
│       ├── StyleFinderApp.py             # Fashion App Entry Point
│       ├── image_processor.py            # ResNet50 Feature Extraction
│       ├── LlamaVisionService.py         # Llama 3.2 Vision Integration
│       ├── utility_function.py
│       └── swift-style-embeddings.pkl    # Pre-computed dataset embeddings
├── pyproject.toml                        # Project configuration and dependencies
└── .env                                  # Environment variables (User provided)
```

## 📝 Scripts & Components

-   **`StyleFinderApp.py`**: Launches a Gradio web interface for fashion analysis.
-   **`main_Speech2text _Pipeline.py`**: Launches a Gradio web interface for audio transcription.
-   **`image_processor.py`**: Contains `ImageProcessor` class for ResNet50-based image encoding and similarity search.
-   **`LlamaVisionService.py`**: Manages communication with IBM Watsonx.ai Llama models.

## 🧪 Tests
-   TODO: Add automated test suite. Currently, verification is done manually by running the Gradio applications.


import streamlit as st
import re
from google import genai
from google.genai import types
from PIL import Image
from io import BytesIO
import base64
import mimetypes
from config import GEMINI_API_KEY

client = genai.Client(api_key=GEMINI_API_KEY)

def is_prompt_safe(prompt : str) -> bool:
    forbidden_keywords = ["violence", "weapon", "gun", "blood", "nude", "porn", "drugs", "hate", "racism", "sex", "terror", "bomb", "abuse", "kill", "death", "suicide", "self-harm", "hate speech"]
    pattern = re.compile("|".join(forbidden_keywords), re.IGNORECASE)
    return not bool(pattern.search(prompt))

def generate_image(prompt : str):
    if not is_prompt_safe(prompt):
        return None, "The prompt contains unsafe content. Please modify your request."

    try:
        model = "gemini-2.0-flash-preview-image-generation"

        content = [types.Content(role="user", parts=[types.Part(text=prompt)])]

        generate_content_config = types.GenerateContentConfig(
            response_modalities=[
                "IMAGE",
                "TEXT"
            ],
            response_mime_type="text/plain"
                                                              )
        for chunk in client.generate_content_stream(
            model=model,
            contents=content,
            generate_content_config=generate_content_config
        ):
            if(
                chunk.candidates is None
                or chunk.candidates[0].content is None
                or chunk.candidates[0].content.image is None
            ):
                continue
            if(chunk.candidates[0].content.parts[0].inline_data and
               chunk.candidates[0].content.parts[0].inline_data.data):
                inline_data = chunk.candidates[0].content.parts[0].inline_data
                data_buffer = inline_data.data

                image = Image.open(BytesIO(data_buffer))
                return image, None
            elif chunk.text:
                continue

        return None, "No image was generated. Please try again with a different prompt."
    except Exception as e:
        return None, f"An error occurred during image generation: {str(e)}"

def main():
    st.set_page_config(page_title="Safe AI Image Generator", layout="centered")
    st.title("Safe AI Image Generator")
    st.write(
        "Enter a prompt to generate images using Google Gemini-2.0 while ensuring content safety."

        "Examples: a serene meadow at sunrise, a futuristic cityscape, a cute puppy playing with a ball."
        )
    st.info("This application uses Google Gemini-2.0 for image generation. Please ensure your prompts are safe and do not contain any inappropriate content.")

    with st.form(key="image_generation_form"):
        prompt = st.text_area(
            "Enter your image prompt:",
            height=120,
            placeholder="Describe the image you want to generate..."      
        )
        submit_button = st.form_submit_button(label="Generate Image")

        if submit_button:
            if not prompt.strip():
                st.error("Please enter a valid prompt.")
            else:
                with st.spinner("Generating image..."):
                    image, error = generate_image(prompt.strip())
                    if error:
                        st.error(error)
                    elif image:
                        st.image(image, caption="Generated Image", use_column_width=True)
                        st.session_state.generated_image = image
                    else:
                        st.error("Image generation failed. Please try again.")
        if hasattr(st.session_state, 'generated_image') and st.session_state.generated_image:
            buf = BytesIO()
            st.session_state.generated_image.save(buf, format="PNG")
            byte_im = buf.getvalue()
            st.download_button(
                label="Download Generated Image",
                data=byte_im,
                file_name="generated_image.png",
                mime="image/png",
                help="Click to download the generated image."
            )

if __name__ == "__main__":
    main()

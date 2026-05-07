"""
EE471 - Modern Software Development
Week 10 - In-Class Exercise - Task 2

OOP-based HuggingFace Transformers demo with Gradio interface.

This file includes:
- A "Behind the Pipeline" demo following HuggingFace LLM Course Chapter 2
- 10 transformer tasks from Task 1 implemented in an OOP manner
- A Gradio front end for interactive testing
"""

import os
import gradio as gr
from transformers import pipeline


class TransformerDemo:
    def __init__(self):
        self.models = {}

        # FFmpeg path for Windows ASR support
        ffmpeg_bin = (
            r"C:\Users\İlham\AppData\Local\Microsoft\WinGet\Packages"
            r"\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe"
            r"\ffmpeg-8.1.1-full_build\bin"
        )

        if os.path.isdir(ffmpeg_bin):
            os.environ["PATH"] = ffmpeg_bin + os.pathsep + os.environ["PATH"]

    def get_pipeline(self, key, task, model=None, **kwargs):
        """
        Lazy pipeline loader.
        The model is loaded only when the related task is used for the first time.
        """
        if key not in self.models:
            if model:
                self.models[key] = pipeline(task=task, model=model, **kwargs)
            else:
                self.models[key] = pipeline(task=task, **kwargs)

        return self.models[key]

    # 0. Behind the Pipeline - Chapter 2 style
    def behind_pipeline_sentiment(self, text1, text2):
        """
        This method manually shows what happens behind a sentiment-analysis pipeline:
        1. Tokenization
        2. Model forward pass
        3. Logits
        4. Softmax probabilities
        5. Final label selection
        """
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        import torch

        key = "behind_pipeline_sentiment"
        checkpoint = "distilbert-base-uncased-finetuned-sst-2-english"

        if key not in self.models:
            tokenizer = AutoTokenizer.from_pretrained(checkpoint)
            model = AutoModelForSequenceClassification.from_pretrained(checkpoint)
            self.models[key] = (tokenizer, model)

        tokenizer, model = self.models[key]

        sentences = [text1, text2]

        inputs = tokenizer(
            sentences,
            padding=True,
            truncation=True,
            return_tensors="pt"
        )

        with torch.no_grad():
            outputs = model(**inputs)

        logits = outputs.logits
        probabilities = torch.nn.functional.softmax(logits, dim=-1)

        output = "BEHIND THE PIPELINE DEMO\n"
        output += "========================\n\n"

        output += "1) RAW INPUT SENTENCES\n"
        output += "----------------------\n"
        for sentence in sentences:
            output += f"- {sentence}\n"

        output += "\n2) TOKENIZER OUTPUT\n"
        output += "-------------------\n"
        output += f"Input IDs:\n{inputs['input_ids']}\n\n"
        output += f"Attention Mask:\n{inputs['attention_mask']}\n\n"

        output += "3) RAW MODEL OUTPUT LOGITS\n"
        output += "--------------------------\n"
        output += f"{logits}\n\n"

        output += "4) SOFTMAX PROBABILITIES + FINAL LABELS\n"
        output += "---------------------------------------\n"

        for i, sentence in enumerate(sentences):
            probs = probabilities[i]
            predicted_class_id = torch.argmax(probs).item()
            predicted_label = model.config.id2label[predicted_class_id]

            output += f"Sentence: {sentence}\n"
            output += f"NEGATIVE probability: {probs[0].item() * 100:.2f}%\n"
            output += f"POSITIVE probability: {probs[1].item() * 100:.2f}%\n"
            output += f"Final prediction: {predicted_label}\n\n"

        return output

    # 1. Sentiment Analysis
    def sentiment_analysis(self, text):
        classifier = self.get_pipeline(
            key="sentiment",
            task="sentiment-analysis"
        )

        result = classifier(text)[0]

        label = result["label"]
        score = result["score"] * 100

        return f"Label: {label}\nConfidence: {score:.2f}%"

    # 2. Zero-Shot Classification
    def zero_shot_classification(self, text, labels):
        classifier = self.get_pipeline(
            key="zero_shot",
            task="zero-shot-classification"
        )

        label_list = [label.strip() for label in labels.split(",") if label.strip()]
        result = classifier(text, candidate_labels=label_list)

        output = f"Text: {text}\n\n"
        output += "Classification scores:\n\n"

        for label, score in zip(result["labels"], result["scores"]):
            output += f"- {label}: {score * 100:.2f}%\n"

        return output

    # 3. Text Generation
    def text_generation(self, prompt):
        generator = self.get_pipeline(
            key="text_generation",
            task="text-generation",
            model="HuggingFaceTB/SmolLM2-360M"
        )

        results = generator(
            prompt,
            max_new_tokens=35,
            num_return_sequences=2,
            do_sample=True
        )

        output = ""

        for i, item in enumerate(results, 1):
            output += f"Option {i}:\n{item['generated_text']}\n\n"

        return output

    # 4. Mask Filling
    def mask_filling(self, text):
        unmasker = self.get_pipeline(
            key="mask_filling",
            task="fill-mask"
        )

        results = unmasker(text, top_k=3)

        output = "Top predictions:\n\n"

        for item in results:
            output += f"- {item['sequence']} | Score: {item['score'] * 100:.2f}%\n"

        return output

    # 5. Named Entity Recognition
    def named_entity_recognition(self, text):
        ner = self.get_pipeline(
            key="ner",
            task="token-classification",
            aggregation_strategy="simple"
        )

        results = ner(text)

        output = "Named entities:\n\n"

        for entity in results:
            output += (
                f"- Entity: {entity['word']}\n"
                f"  Type: {entity['entity_group']}\n"
                f"  Confidence: {entity['score'] * 100:.2f}%\n\n"
            )

        return output

    # 6. Question Answering
    def question_answering(self, question, context):
        """
        Manual QA implementation because some Transformers versions may not expose
        'question-answering' as a pipeline task.
        """
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer
        import torch

        key = "qa_manual"

        if key not in self.models:
            model_name = "deepset/roberta-base-squad2"

            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForQuestionAnswering.from_pretrained(model_name)

            self.models[key] = (tokenizer, model)

        tokenizer, model = self.models[key]

        inputs = tokenizer(question, context, return_tensors="pt")

        with torch.no_grad():
            outputs = model(**inputs)

        start = outputs.start_logits.argmax()
        end = outputs.end_logits.argmax() + 1

        answer = tokenizer.convert_tokens_to_string(
            tokenizer.convert_ids_to_tokens(inputs["input_ids"][0][start:end])
        )

        return (
            f"Question: {question}\n\n"
            f"Answer: {answer}"
        )

    # 7. Summarization
    def summarization(self, text):
        """
        Manual summarization implementation because some Transformers versions may not expose
        'summarization' as a pipeline task.
        """
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        import torch

        key = "summarization_manual"

        if key not in self.models:
            model_name = "facebook/bart-large-cnn"

            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

            self.models[key] = (tokenizer, model)

        tokenizer, model = self.models[key]

        inputs = tokenizer(text.strip(), return_tensors="pt", truncation=True)

        with torch.no_grad():
            summary_ids = model.generate(
                inputs["input_ids"],
                max_new_tokens=80,
                min_new_tokens=30
            )

        summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)

        return summary

    # 8. Translation
    def translation(self, text):
        """
        Manual translation implementation because some Transformers versions may not expose
        'translation' as a pipeline task.
        """
        from transformers import MarianTokenizer, MarianMTModel

        key = "translation_manual"

        if key not in self.models:
            model_name = "Helsinki-NLP/opus-mt-en-fr"
            translation_cache = r"C:\hf_cache_translation"

            tokenizer = MarianTokenizer.from_pretrained(
                model_name,
                cache_dir=translation_cache
            )

            model = MarianMTModel.from_pretrained(
                model_name,
                cache_dir=translation_cache
            )

            self.models[key] = (tokenizer, model)

        tokenizer, model = self.models[key]

        inputs = tokenizer([text], return_tensors="pt", truncation=True)
        translated_ids = model.generate(**inputs)
        translated = tokenizer.decode(translated_ids[0], skip_special_tokens=True)

        return translated

    # 9. Image Classification
    def image_classification(self, image):
        if image is None:
            return "Please upload an image first."

        classifier = self.get_pipeline(
            key="image_classification",
            task="image-classification",
            model="google/vit-base-patch16-224"
        )

        results = classifier(image)

        output = "Top image predictions:\n\n"

        for item in results[:3]:
            output += f"- {item['label']} | Score: {item['score'] * 100:.2f}%\n"

        return output

    # 10. Automatic Speech Recognition
    def automatic_speech_recognition(self, audio_file):
        if audio_file is None:
            return "Please upload an audio file first."

        transcriber = self.get_pipeline(
            key="asr",
            task="automatic-speech-recognition",
            model="openai/whisper-large-v3"
        )

        result = transcriber(
            audio_file,
            generate_kwargs={"language": "en", "task": "transcribe"}
        )

        return result["text"]


demo_model = TransformerDemo()


def build_interface():
    with gr.Blocks(title="EE471 Week 10 - Task 2") as app:
        gr.Markdown("# EE471 Week 10 - HuggingFace Transformers Demo")
        gr.Markdown(
            "This Gradio app demonstrates HuggingFace Transformer tasks "
            "implemented with an object-oriented Python class. "
            "It also includes a Chapter 2 style 'Behind the Pipeline' demonstration."
        )

        with gr.Tab("0. Behind Pipeline"):
            bp_text1 = gr.Textbox(
                label="First Text",
                value="I've been waiting for a EE471 course my whole life."
            )

            bp_text2 = gr.Textbox(
                label="Second Text",
                value="I hate EE471 course"
            )

            bp_output = gr.Textbox(
                label="Tokenizer → Model → Logits → Softmax → Label",
                lines=22
            )

            gr.Button("Run Behind Pipeline Demo").click(
                demo_model.behind_pipeline_sentiment,
                inputs=[bp_text1, bp_text2],
                outputs=bp_output
            )

        with gr.Tab("1. Sentiment Analysis"):
            sentiment_input = gr.Textbox(
                label="Input Text",
                value="I hate EE471 course"
            )

            sentiment_output = gr.Textbox(label="Result")

            gr.Button("Run").click(
                demo_model.sentiment_analysis,
                inputs=sentiment_input,
                outputs=sentiment_output
            )

        with gr.Tab("2. Zero-Shot Classification"):
            zero_text = gr.Textbox(
                label="Input Text",
                value="Berkshire keeps their cash reserves at an extremely high level."
            )

            zero_labels = gr.Textbox(
                label="Candidate Labels",
                value="finance, politics, sports, technology"
            )

            zero_output = gr.Textbox(label="Result", lines=8)

            gr.Button("Run").click(
                demo_model.zero_shot_classification,
                inputs=[zero_text, zero_labels],
                outputs=zero_output
            )

        with gr.Tab("3. Text Generation"):
            generation_input = gr.Textbox(
                label="Prompt",
                value="If I continue to successfully complete all in-class exercises in EE471 course,"
            )

            generation_output = gr.Textbox(label="Generated Text", lines=6)

            gr.Button("Run").click(
                demo_model.text_generation,
                inputs=generation_input,
                outputs=generation_output
            )

        with gr.Tab("4. Mask Filling"):
            mask_input = gr.Textbox(
                label="Input Text",
                value="To understand generative AI, one must study <mask> well."
            )

            mask_output = gr.Textbox(label="Top Predictions", lines=5)

            gr.Button("Run").click(
                demo_model.mask_filling,
                inputs=mask_input,
                outputs=mask_output
            )

        with gr.Tab("5. Named Entity Recognition"):
            ner_input = gr.Textbox(
                label="Input Text",
                value=(
                    "I am Nate, a research assistant in Izmir Institute of Technology, "
                    "and currently living and working in beautiful city İzmir in Türkiye."
                )
            )

            ner_output = gr.Textbox(label="Entities", lines=8)

            gr.Button("Run").click(
                demo_model.named_entity_recognition,
                inputs=ner_input,
                outputs=ner_output
            )

        with gr.Tab("6. Question Answering"):
            qa_context = gr.Textbox(
                label="Context",
                lines=4,
                value=(
                    "I am Nate, a research assistant in Izmir Institute of Technology, "
                    "and currently living and working in beautiful city İzmir in Türkiye."
                )
            )

            qa_question = gr.Textbox(
                label="Question",
                value="Where does Nate work?"
            )

            qa_output = gr.Textbox(label="Answer", lines=4)

            gr.Button("Run").click(
                demo_model.question_answering,
                inputs=[qa_question, qa_context],
                outputs=qa_output
            )

        with gr.Tab("7. Summarization"):
            summary_input = gr.Textbox(
                label="Input Text",
                lines=8,
                value=(
                    "The 2008 Global Financial Crisis stands as the most severe economic collapse "
                    "of the 21st century, often compared to the Great Depression of the 1930s. "
                    "Triggered by the bursting of the United States housing bubble, its effects "
                    "rippled across the globe, leading to the collapse of major financial institutions "
                    "and a deep international recession. The crisis began with the subprime mortgage "
                    "market. In the early 2000s, low interest rates and a push for homeownership led "
                    "banks to issue high-risk loans to borrowers with poor credit."
                )
            )

            summary_output = gr.Textbox(label="Summary", lines=5)

            gr.Button("Run").click(
                demo_model.summarization,
                inputs=summary_input,
                outputs=summary_output
            )

        with gr.Tab("8. Translation EN to FR"):
            translation_input = gr.Textbox(
                label="English Text",
                value=(
                    "The 2008 Global Financial Crisis stands as the most severe economic collapse "
                    "of the 21st century, often compared to the Great Depression."
                )
            )

            translation_output = gr.Textbox(label="French Translation", lines=4)

            gr.Button("Run").click(
                demo_model.translation,
                inputs=translation_input,
                outputs=translation_output
            )

        with gr.Tab("9. Image Classification"):
            image_input = gr.Image(
                label="Upload Image",
                type="pil"
            )

            image_output = gr.Textbox(label="Predictions", lines=5)

            gr.Button("Run").click(
                demo_model.image_classification,
                inputs=image_input,
                outputs=image_output
            )

        with gr.Tab("10. Automatic Speech Recognition"):
            audio_input = gr.Audio(
                label="Upload Audio",
                type="filepath"
            )

            audio_output = gr.Textbox(label="Transcript", lines=5)

            gr.Button("Run").click(
                demo_model.automatic_speech_recognition,
                inputs=audio_input,
                outputs=audio_output
            )

    return app


if __name__ == "__main__":
    app = build_interface()
    app.launch()
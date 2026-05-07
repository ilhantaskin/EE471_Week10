"""
EE471 - Modern Software Development
Week 10 - In-Class Exercise - Task 1
HuggingFace Transformers Pipeline Demo
"""

from transformers import pipeline


# ─────────────────────────────────────────────
# 1. Sentiment Analysis
# ─────────────────────────────────────────────
def sentiment_analysis():
    print("\n" + "="*60)
    print("1. SENTIMENT ANALYSIS")
    print("="*60)
    classifier = pipeline("sentiment-analysis")
    sentences = [
        "I've been waiting for a EE471 course my whole life.",
        "I hate EE471 course"
    ]
    results = classifier(sentences)
    for sentence, result in zip(sentences, results):
        print(f"  Text   : {sentence}")
        print(f"  Result : {result}\n")


# ─────────────────────────────────────────────
# 2. Zero-Shot Classification
# ─────────────────────────────────────────────
def zero_shot_classification():
    print("\n" + "="*60)
    print("2. ZERO-SHOT CLASSIFICATION")
    print("="*60)
    classifier = pipeline("zero-shot-classification")
    text = "Berkshire keeps their cash reserves at an extremely high level."
    labels = ["finance", "politics", "sports", "technology"]
    result = classifier(text, candidate_labels=labels)
    print(f"  Text  : {text}")
    print(f"  Result: {result}")


# ─────────────────────────────────────────────
# 3. Text Generation
# ─────────────────────────────────────────────
def text_generation():
    print("\n" + "="*60)
    print("3. TEXT GENERATION")
    print("="*60)
    generator = pipeline("text-generation", model="HuggingFaceTB/SmolLM2-360M")
    prompt = "If I continue to successfully complete all in-class exercises in EE471 course,"
    results = generator(prompt, max_new_tokens=35, num_return_sequences=2)
    print(f"  Prompt: {prompt}\n")
    for i, result in enumerate(results, 1):
        print(f"  Option {i}: {result['generated_text']}\n")


# ─────────────────────────────────────────────
# 4. Mask Filling
# ─────────────────────────────────────────────
def mask_filling():
    print("\n" + "="*60)
    print("4. MASK FILLING")
    print("="*60)
    unmasker = pipeline("fill-mask")
    # <mask> is the special token for bert-based models
    text = "To understand generative AI, one must study <mask> well."
    results = unmasker(text, top_k=3)
    print(f"  Text: {text}\n")
    for result in results:
        print(f"  → {result['sequence']}  (score: {result['score']:.4f})")


# ─────────────────────────────────────────────
# 5. Named Entity Recognition (NER)
# ─────────────────────────────────────────────
def named_entity_recognition():
    print("\n" + "="*60)
    print("5. NAMED ENTITY RECOGNITION")
    print("="*60)
    ner = pipeline("token-classification", aggregation_strategy="simple")
    text = (
        "I am Nate, a research assistant in Izmir Institute of Technology, "
        "and currently living and working in beautiful city İzmir in Türkiye."
    )
    results = ner(text)
    print(f"  Text: {text}\n")
    for entity in results:
        print(f"  Entity: {entity['word']:<30} | Type: {entity['entity_group']} | Score: {entity['score']:.4f}")
    return results  # returned for QA step


# ─────────────────────────────────────────────
# 6. Question Answering (Validation of NER)
# ─────────────────────────────────────────────
def question_answering():
    print("\n" + "="*60)
    print("6. QUESTION ANSWERING (Validating NER)")
    print("="*60)
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer
    import torch

    model_name = "deepset/roberta-base-squad2"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForQuestionAnswering.from_pretrained(model_name)

    context = (
        "I am Nate, a research assistant in Izmir Institute of Technology, "
        "and currently living and working in beautiful city İzmir in Türkiye."
    )
    questions = [
        "Who is the person?",
        "Where does Nate work?",
        "Where does Nate live?",
    ]

    for q in questions:
        inputs = tokenizer(q, context, return_tensors="pt")
        with torch.no_grad():
            outputs = model(**inputs)
        start = outputs.start_logits.argmax()
        end = outputs.end_logits.argmax() + 1
        answer = tokenizer.convert_tokens_to_string(
            tokenizer.convert_ids_to_tokens(inputs["input_ids"][0][start:end])
        )
        print(f"  Q: {q}")
        print(f"  A: {answer}\n")


# ─────────────────────────────────────────────
# 7. Summarization
# ─────────────────────────────────────────────
def summarization():
    print("\n" + "="*60)
    print("7. SUMMARIZATION")
    print("="*60)
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    import torch

    model_name = "facebook/bart-large-cnn"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    text = """
    The 2008 Global Financial Crisis stands as the most severe economic collapse of the 21st century, 
    often compared to the Great Depression of the 1930s. Triggered by the bursting of the United States 
    housing bubble, its effects rippled across the globe, leading to the collapse of major financial 
    institutions and a deep international recession. The crisis began with the subprime mortgage market. 
    In the early 2000s, low interest rates and a push for homeownership led banks to issue high-risk loans 
    to borrowers with poor credit.
    """
    inputs = tokenizer(text.strip(), return_tensors="pt", truncation=True)
    with torch.no_grad():
        summary_ids = model.generate(inputs["input_ids"], max_new_tokens=80, min_new_tokens=30)
    summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    print(f"  Original: {text.strip()}\n")
    print(f"  Summary : {summary}")


# ─────────────────────────────────────────────
# 8. Translation (English → French)
# ─────────────────────────────────────────────
def translation():
    print("\n" + "="*60)
    print("8. TRANSLATION (EN → FR)")
    print("="*60)
    from transformers import MarianTokenizer, MarianMTModel

    model_name = "Helsinki-NLP/opus-mt-en-fr"
    translation_cache = r"C:\hf_cache_translation"

    tokenizer = MarianTokenizer.from_pretrained(
        model_name,
        cache_dir=translation_cache,
        force_download=True
    )
    model = MarianMTModel.from_pretrained(
        model_name,
        cache_dir=translation_cache,
        force_download=True
    )

    text = (
        "The 2008 Global Financial Crisis stands as the most severe economic collapse "
        "of the 21st century, often compared to the Great Depression."
    )
    inputs = tokenizer([text], return_tensors="pt", truncation=True)
    translated_ids = model.generate(**inputs)
    translated = tokenizer.decode(translated_ids[0], skip_special_tokens=True)
    print(f"  Original   : {text}")
    print(f"  Translated : {translated}")
# ─────────────────────────────────────────────
# 9. Image Classification (Google ViT)
# ─────────────────────────────────────────────
def image_classification():
    print("\n" + "="*60)
    print("9. IMAGE CLASSIFICATION (google/vit-base-patch16-224)")
    print("="*60)
    classifier = pipeline("image-classification", model="google/vit-base-patch16-224")
    image_url = (
        "https://huggingface.co/datasets/huggingface/documentation-images"
        "/resolve/main/pipeline-cat-chonk.jpeg"
    )
    results = classifier(image_url)
    print(f"  Image URL: {image_url}\n")
    for r in results[:3]:
        print(f"  Label: {r['label']:<50} | Score: {r['score']:.4f}")


# ─────────────────────────────────────────────
# 10. Automatic Speech Recognition (Whisper)
# ─────────────────────────────────────────────
def automatic_speech_recognition():
    print("\n" + "="*60)
    print("10. AUTOMATIC SPEECH RECOGNITION (openai/whisper-large-v3)")
    print("="*60)

    import os
    from transformers import pipeline

    ffmpeg_bin = r"C:\Users\İlham\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-8.1.1-full_build\bin"
    os.environ["PATH"] = ffmpeg_bin + os.pathsep + os.environ["PATH"]

    transcriber = pipeline(
        task="automatic-speech-recognition",
        model="openai/whisper-large-v3"
    )

    audio_url = "https://huggingface.co/datasets/Narsil/asr_dummy/resolve/main/mlk.flac"
    result = transcriber(audio_url)

    print(f"  Audio URL  : {audio_url}")
    print(f"  Transcript : {result['text']}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("EE471 Week 10 - Task 1: HuggingFace Transformers Pipelines")

    sentiment_analysis()
    zero_shot_classification()
    text_generation()
    mask_filling()
    named_entity_recognition()
    question_answering()
    summarization()
    translation()
    image_classification()
    automatic_speech_recognition()

    print("\n✅ All Task 1 demos completed!")

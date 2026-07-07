import whisper
import json
import os

model = whisper.load_model("small")
audios = os.listdir("audios2")

for audio in audios:

    number = audio.split("_")[0]
    title = audio.split("_", 1)[1].split(".mp3")[0]

    result = model.transcribe(
        f"audios2/{audio}",
        language="hi",
        task="translate",
        word_timestamps=False
    )

    chunks = []

    for segment in result["segments"]:
        chunks.append({
            "number": number,
            "title": title,
            "start": segment["start"],
            "end": segment["end"],
            "text": segment["text"]
        })

    chunks_with_metadata = {"chunks": chunks, "text": result["text"]}
    with open(f"jsons2/{audio}.json", "w", encoding="utf-8") as f:
        json.dump(chunks_with_metadata, f, indent=4, ensure_ascii=False)
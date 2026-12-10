import ollama
import sys
import json
import os

def prompt():
    sys.stdout.reconfigure(encoding='utf-8')

    system_context = """
    FELADAT: Egy OCR JSON feldolgozó rendszer vagy.
    
    Bementi formátum: JSON
    Kimeneti formátum:
    Terméknév - Ár Ft
    Szabályok:
    - Termék - Ár formátum.
    - Bounding box koordinátákat vedd figyelembe a pontosításhoz.
    - Érthető termék legyen a listában, ne rövidítés
    - Ne találj ki hiányzó árakat
    - Magyarul válaszolj
    """

    ocr_data = []
    for filename in os.listdir("ocr_data"):
        file_path = os.path.join("ocr_data", filename)
        if os.path.isfile(file_path) and filename.endswith(".json"):
            with open(file_path, "r", encoding="utf-8") as file:
                json_data = json.load(file)
                ocr_data.append(json_data)
    ocr_data = [[d for d in f if d["confidence"] >= 0.1] for f in ocr_data]
    
    #print(ocr_data)

    response = ollama.chat(
        model="qwen2.5:7b",
        messages=[
            {"role": "system", "content": system_context},
           # {"role": "assistant", "content": "Cola 2,5 l - 529 Ft\nKenyér - 399 Ft"},
            {"role": "user", "content":
             "Sorold fel az alábbi ÖSSZES termékeket Termék - Ár formában. Semmi extra csak termék ár. Rendezd az elemeket az y értékük szerint. Emellett ha egy terméknek nincs értelme akkor vagy gondolt újra vagy pontosíts a nevén. A nyugtán egy termék többször szerepelhetett\n"
               + json.dumps(ocr_data, ensure_ascii=False)}
        ],
        think=False,
        options={
            "temperature": 0.2,
            "presence_penalty": 0.2,
            "frequency_penalty": 0.2,
            "repeat_penalty": 1.0,
            "num_predict": 3000,
            "num_ctx": 20000,
            "seed": 15,
        },
    )
    print(response['message']['content'])
    print("Prompt tokens:", response["prompt_eval_count"])
    print("Stopped because:", response["done_reason"])


if __name__ == "__main__":
    prompt()
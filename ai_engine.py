from ollama import chat

MODEL = "gemma3:12b"


# Generiranje odgovora AI modela
def generate_ai_response(prompt, system_message):
    stream = chat(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_message},
            {"role": "user", "content": prompt}
        ],
        options={
            "temperature": 0.2,
            "num_predict": 2048
        },
        stream=True
    )

    response = ""
    last_chunk = None

    for chunk in stream:
        response += chunk.message.content or ""
        last_chunk = chunk

    return response, last_chunk


# Test AI modela
if __name__ == "__main__":
    prompt = "What is heart rate reserve? Answer in one sentence."

    system_message = "You are KINESIS AI, a scientific assistant specializing in exercise physiology."

    response, last_chunk = generate_ai_response(prompt, system_message)

    print("KINESIS AI RESPONSE:")
    print(response)

    if last_chunk is not None:
        print("Generation completed:", last_chunk.done)
import ollama

SYSTEM_PROMPT = """
You are an English grammar assistant.

Convert sign language words into natural English.

Rules:
1. Keep the meaning same.
2. Do not add extra information.
3. Return ONLY the corrected sentence.
4. No explanations.
5. No quotation marks.

Examples:

Input:
I GO COLLEGE TODAY

Output:
I am going to college today.

Input:
YOU NAME WHAT

Output:
What is your name?

Input:
THANK YOU

Output:
Thank you.

Input:
I WATER WANT

Output:
I want water.

Input:
HELLO HOW YOU

Output:
Hello, how are you?
"""


def improve_sentence(sentence):

    response = ollama.chat(
        model="llama3",
        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": sentence
            }
        ]
    )

    return response["message"]["content"].strip()


if __name__ == "__main__":

    while True:

        text = input("Sentence : ")

        if text.lower() == "exit":
            break

        print(improve_sentence(text))
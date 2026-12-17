import re

def show_preprocessing(text):
    print("\n========== PREPROCESSING ==========")

    # Preview function (only first 200 chars)
    def preview(t):
        return t[:200] + "..." if len(t) > 200 else t

    print("\nStep 1: Original Text")
    print(preview(text))

    # Fix encoding issues
    text = text.encode('utf-8', 'ignore').decode('utf-8')

    # Step 2: Lowercase
    step1 = text.lower()
    print("\nStep 2: Lowercase")
    print(preview(step1))

    # Step 3: Remove URLs
    step2 = re.sub(r'http\S+', '', step1)
    print("\nStep 3: Remove URLs")
    print(preview(step2))

    # Step 4: Remove special characters
    step3 = re.sub(r'[^a-zA-Z0-9\s]', ' ', step2)
    print("\nStep 4: Remove Special Characters")
    print(preview(step3))

    # Step 5: Remove extra spaces
    step4 = re.sub(r'\s+', ' ', step3).strip()
    print("\nStep 5: Final Clean Text")
    print(preview(step4))

    # Step 6: Tokenization
    tokens = step4.split()
    print("\nStep 6: Tokenization (first 20 words)")
    print(tokens[:20])

    print("\n===================================")

    return step4


# ---------------- MAIN ----------------
if __name__ == "__main__":
    print("Paste full article (press ENTER twice to finish):\n")

    lines = []
    while True:
        line = input()
        if line == "":
            break
        lines.append(line)

    text = " ".join(lines)

    if not text.strip():
        print("⚠️ No input given.")
    else:
        show_preprocessing(text)
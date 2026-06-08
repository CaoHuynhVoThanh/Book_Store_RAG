from underthesea import ner, word_tokenize

# simple negation lexicon for Vietnamese (extend as needed)
NEGATION_WORDS = {"không", "chưa", "chẳng", "chả", "không phải", "không bao giờ", "hiếm khi", "không còn"}


def analyze_query(text: str):
    """Extract named entities and negation tokens from Vietnamese query text."""
    ner_result = ner(text)

    persons = []
    locations = []

    for item in ner_result:
        if not item:
            continue
        if isinstance(item, (list, tuple)):
            word = item[0]
            tag = item[1] if len(item) > 1 else ""
        else:
            continue

        tag_up = str(tag).upper()
        if "PER" in tag_up or "PERSON" in tag_up:
            persons.append(word)
        if "LOC" in tag_up or "GPE" in tag_up or "LOCATION" in tag_up:
            locations.append(word)

    tokens = [t.lower() for t in word_tokenize(text)]
    negations = [t for t in tokens if t in NEGATION_WORDS]

    lowered = text.lower()
    for phrase in NEGATION_WORDS:
        if " " in phrase and phrase in lowered and phrase not in negations:
            negations.append(phrase)

    return {"persons": persons, "locations": locations, "negations": negations}


if __name__ == "__main__":
    sample_query = "Tôi muốn đọc sách của Tolkien nhưng không phải truyện ngắn"
    parsed = analyze_query(sample_query)
    print("Parsed query:", parsed)

"""Tweet text cleaning utilities.

The raw dataset contains URLs, @mentions, RT markers, hashtags, HTML entities,
elongated words and encoding noise.  Cleaning is optional (controlled by a
flag) so that its effect can be measured in the ablation study.
"""
import html
import re
import unicodedata

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
RT_RE = re.compile(r"^\s*RT\s+@\w+:\s*", flags=re.IGNORECASE)
HASHTAG_RE = re.compile(r"#(\w+)")
CAMEL_RE = re.compile(r"(?<=[a-z])(?=[A-Z])")
MULTI_SPACE_RE = re.compile(r"\s+")
ELONGATED_RE = re.compile(r"(\w)\1{2,}")
EMOTICON_MAP = {
    ":)": " happy ",
    ":-)": " happy ",
    ":D": " happy ",
    ":-D": " happy ",
    ":(": " sad ",
    ":-(": " sad ",
    ":'(": " cry ",
    ":/": " annoyed ",
    ";)": " wink ",
    "<3": " love ",
}


def clean_tweet(text: str, lowercase: bool = False) -> str:
    """Clean a raw tweet while keeping sentiment-bearing content."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = html.unescape(text)
    text = RT_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    for emo, word in EMOTICON_MAP.items():
        text = text.replace(emo, word)
    # Split hashtags into separate words so the tokenizer sees the components.
    def _split_tag(m):
        body = m.group(1)
        body = CAMEL_RE.sub(" ", body)
        body = body.replace("_", " ")
        return " " + body + " "
    text = HASHTAG_RE.sub(_split_tag, text)
    # Collapse elongated words (e.g. "sooooo" -> "soo").
    text = ELONGATED_RE.sub(r"\1\1", text)
    # Remove leftover control / replacement characters.
    text = "".join(ch if ch.isprintable() or ch == " " else " " for ch in text)
    if lowercase:
        text = text.lower()
    text = MULTI_SPACE_RE.sub(" ", text).strip()
    return text


if __name__ == "__main__":
    import sys
    for s in sys.argv[1:]:
        print(clean_tweet(s))

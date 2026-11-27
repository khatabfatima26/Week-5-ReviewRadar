"""Text cleaning shared by training, evaluation and the app.

Roman Urdu has no fixed spelling: "nahi", "nhi", "nai" and "nahin" are the same
word. We map the most common variants to one form so both models see fewer
duplicate tokens. Only clearly Roman Urdu spellings are mapped, so English words
are left alone (e.g. "bat", "me" and "he" are NOT changed).
"""
import re

# variant -> standard spelling (keep this list conservative)
ROMAN_URDU_VARIANTS = {
    # negation
    "nhi": "nahi", "nai": "nahi", "nahin": "nahi", "nahe": "nahi", "nae": "nahi", "ni": "nahi",
    # "is / are"
    "hy": "hai", "hae": "hai", "haii": "hai", "hn": "hain", "hen": "hain", "hein": "hain",
    # very / a lot
    "bht": "bohat", "bhot": "bohat", "bohot": "bohat", "bahut": "bohat", "bohut": "bohat", "bahot": "bohat",
    # good / bad
    "acha": "acha", "achha": "acha", "acchha": "acha", "achaa": "acha", "achi": "achi", "achhi": "achi",
    "bura": "bura", "buri": "buri", "kharab": "kharab", "khrab": "kharab", "kharaab": "kharab",
    "bekar": "bekaar", "bekaar": "bekaar", "bakwas": "bakwaas", "bkwas": "bakwaas",
    "zbrdst": "zabardast", "zbardast": "zabardast", "zabrdast": "zabardast",
    # what / why / how
    "kia": "kya", "kaya": "kya", "kyaa": "kya", "kiu": "kyun", "kyu": "kyun", "q": "kyun",
    # common words
    "bt": "baat", "bat": "bat", "ap": "aap", "tm": "tum", "yr": "yaar", "yar": "yaar",
    "mjhe": "mujhe", "mujy": "mujhe", "muje": "mujhe", "phr": "phir", "fir": "phir",
    "sb": "sab", "sath": "saath", "lekin": "lekin", "lkn": "lekin", "lakin": "lekin",
    "shukria": "shukriya", "shukrya": "shukriya", "pls": "please", "plz": "please",
    "thx": "thanks", "thnx": "thanks",
}

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
REPEAT_RE = re.compile(r"(.)\1{2,}")        # "sooooo" -> "soo"
SPACE_RE = re.compile(r"\s+")
WORD_RE = re.compile(r"[a-z]+")
TOKEN_RE = re.compile(r"[a-z]+|[^a-z\s]", re.IGNORECASE)


def normalise(text: str) -> str:
    """Lower-case, strip URLs/mentions, shorten repeated letters, unify Roman Urdu spellings."""
    text = str(text).lower()
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = REPEAT_RE.sub(r"\1\1", text)
    # map variants word by word, also when punctuation is attached ("hy," or "nhi.")
    text = WORD_RE.sub(lambda m: ROMAN_URDU_VARIANTS.get(m.group(0), m.group(0)), text)
    return SPACE_RE.sub(" ", text).strip()


def tokens(text: str):
    """Simple word tokens (letters only) used for keyword extraction."""
    return re.findall(r"[a-z]{2,}", normalise(text))


# Very common Roman Urdu function words, used as stop words for keywords
ROMAN_URDU_STOPWORDS = {
    "hai", "hain", "ka", "ki", "ke", "ko", "se", "aur", "ye", "yeh", "wo", "woh", "is", "us", "ne",
    "to", "tu", "bhi", "hi", "main", "mein", "mai", "me", "ho", "tha", "thi", "the", "kya", "kar",
    "kr", "karo", "kare", "par", "pe", "per", "ek", "aik", "jo", "ab", "sab", "koi", "kuch", "nahi",
    "na", "ya", "ky", "k", "h", "b", "hy", "hum", "ham", "ap", "aap", "tum", "un", "in", "jab",
    "tak", "liye", "lye", "raha", "rahi", "rahe", "gaya", "gayi", "diya", "kiya", "hua", "hui",
    "wala", "wali", "wale", "apna", "apni", "apne", "mera", "meri", "mere", "tera", "teri", "tere",
    "allah", "pakistan", "bhai", "sir", "ji", "je", "ha", "han", "kay", "ky", "sy", "say", "ga", "gi",
    "gay", "pr", "bi", "nai", "hn", "kia", "ya", "yeh", "jo", "ap", "aj", "aaj", "wo", "unka", "uska",
}

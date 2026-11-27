import math
from collections import Counter, defaultdict

from httpx2 import query
from articles import ARTICLES
from search_engine_starter import BREAK_IT

def tokenize(text):
    chars = [ch if ch.isalnum() else " " for ch in text.lower()]
    return "".join(chars).split()

def build_index(articles):
    index = defaultdict(dict)
    lengths = {}
    for doc_id, (title, text) in enumerate(articles):
        words = tokenize(title + " " + text)
        lengths[doc_id] = len(words)
        for word in words:
            index[word][doc_id] = index[word].get(doc_id, 0) + 1
    return index, lengths

INDEX, LENGTHS = build_index(ARTICLES)
N = len(ARTICLES)

def score_count(query):
    scores = Counter()
    for term in tokenize(query):
        for doc_id, count in INDEX.get(term, {}).items():
            scores[doc_id] += count
    return scores

def score_tf(query):
    scores = Counter()
    for term in tokenize(query):
        for doc_id, count in INDEX.get(term, {}).items():
            scores[doc_id] += count / LENGTHS[doc_id]
    return scores

def idf(term):
    docs_with_term = len(INDEX.get(term, {}))
    if docs_with_term == 0:
        return 0
    return math.log(N / docs_with_term)

def score_tfidf(query):
    scores = Counter()
    for term in tokenize(query):
        for doc_id, count in INDEX.get(term, {}).items():
            scores[doc_id] += count / LENGTHS[doc_id] * idf(term)
    return scores

RANKERS = {"COUNT": score_count, "TF": score_tf, "TF-IDF": score_tfidf}


def search(query, ranker="TF-IDF", k=3):
    scores = RANKERS[ranker](query)
    ranked = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
    return [(ARTICLES[doc_id][0], score) for doc_id, score in ranked[:k] if score > 0]

def snippet(title, query, bold=False):
    text = dict(ARTICLES)[title]
    terms = set(tokenize(query))
    sentences = text.replace("; ", ". ").split(". ")
    best = max(sentences, key=lambda s: sum(idf(w) for w in set(tokenize(s)) & terms))
    marked = []
    for word in best.split():
        if word.lower().strip(".,;:") in terms:
            word = f"**{word}**" if bold else word.upper()
        marked.append(word)
    return " ".join(marked)

JUDGED_QUERIES = [("the history of pizza", "The History of Pizza"),
    ("red planet rover", "Mars Rovers"),
    ("how do bees make honey", "Honey Bees"),
    ("the moon and the earth", "The Moon"),
    ("chess world champion", "Chess"),
    ("cricket bat and ball", "Cricket"),
    ("where does chocolate come from", "Chocolate"),
    ("the colours of the rainbow", "How Rainbows Form"),
    ("lava from a volcano", "Volcanoes"),
    ("dinosaur fossils", "Dinosaurs"),]

def wars():
    print(f"{'query':<32}" + "".join(f"{name:<24}" for name in RANKERS))
    wins = Counter()
    for query,right in JUDGED_QUERIES:
        row = f"{query:<32}"
        for name in RANKERS:
            results = search(query, name, k=1)
            if results and results[0][0] == right:
                wins[name] += 1
                row += f"{'WIN':<24}"
            else:
                row += f"{'':<24}"
        print(row)
        print(f"{'WINS':<32}" + "".join(f"{f'{wins[n]}/{len(JUDGED_QUERIES)}':<24}" for n in RANKERS))

def index_report():
    print(f"Index: {len(INDEX)} different words across {N} articles\n")
    print("words found MOST often (lowest IDF):")
    for word in sorted(INDEX, key=lambda w: idf(w)):
        if idf(word) == 0:
            break
        print(f"  {word}: {len(INDEX[word])} articles")

BREAK_IT = ("dinosaur","sweetfood","the")

if __name__ == "__main__":
    index_report()
    print()
    wars()
    print("\nBreak it:")
    for query in BREAK_IT:
        found = [title for title,_ in search(query, k=3)]
        print(f"   {query!r:<13} -> {found or 'nothing found'}")
        print("\nYour turn ('quit' to stop)")
        while True:
            query = input("\n> ")
            if query.strip().lower() == "quit":
                        break
            for rank, (title, score) in enumerate(search(query), 1):
                        print(f"  {rank}. {title}  (score {score:.3f})")
                        print(f"     ...{snippet(title, query)}...")
                        
            

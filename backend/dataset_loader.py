from datasets import load_dataset

def load_small_dataset(limit=3000):
    dataset = load_dataset("xsum")

    articles = []
    summaries = []

    for i in range(limit):
        articles.append(dataset["train"][i]["document"])
        summaries.append(dataset["train"][i]["summary"])

    return articles, summaries
from src.agent import DrugRepurposingAgent


def main() -> None:
    agent = DrugRepurposingAgent()
    for disease in agent.cfg["seed_diseases"]:
        articles = agent.biomed.search_pubmed(disease, max_results=12)
        added = agent.upsert_articles(articles, disease)
        print(f"Seeded {disease}: fetched={len(articles)}, new_upserted={added}")
    print(f"Total indexed abstracts in Chroma: {agent.collection.count()}")


if __name__ == "__main__":
    main()

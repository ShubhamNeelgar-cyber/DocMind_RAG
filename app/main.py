from rag_pipeline import get_rag_response


def main():
    print("\n📘 DocuMind RAG Assistant")
    print("Type 'exit' to quit")

    while True:
        query = input("\nAsk a question: ")

        if query.lower() == "exit":
            break

        answer, sources = get_rag_response(query)

        print("\n🧠 Answer:")
        print(answer)

        # Show only the top retrieved source
        if sources:
            print("\n📄 Retrieved Source:\n")
            print(sources[0].page_content)


if __name__ == "__main__":
    main()

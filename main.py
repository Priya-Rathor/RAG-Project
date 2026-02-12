from pipeline import build_knowledge_base
from agent import create_rag_agent, query_with_agent
import sys


def main():
    """Main function."""
    print("=" * 60)
    print("🤖 Agentic RAG Pipeline (Powered by Gemini AI)")
    print("=" * 60)

    # Check if user wants to rebuild database
    force_rebuild = False
    if len(sys.argv) > 1 and sys.argv[1] == "--rebuild":
        force_rebuild = True
        print("\n🔄 Force rebuild mode enabled")

    # Build knowledge base
    print("\n1. Building knowledge base...")
    vectorstore = build_knowledge_base(force_rebuild=force_rebuild)

    if not vectorstore:
        print("\n❌ Failed to create knowledge base!")
        print("   Make sure you have PDF files in the 'documents' folder.")
        return

    print("✓ Knowledge base ready\n")

    # Create agent
    print("2. Initializing Gemini agent...")
    try:
        agent = create_rag_agent(vectorstore)
        print("✓ Agent ready\n")
    except Exception as e:
        print(f"❌ Failed to create agent: {e}")
        return

    # Interactive Q&A
    print("=" * 60)
    print("Ask questions (RAG agent will retrieve + reason)")
    print("Type 'quit' to exit")
    print("Type 'rebuild' to rebuild the vector database")
    print("=" * 60)

    while True:
        try:
            question = input("\n❓ Your question: ").strip()

            if question.lower() in {"quit", "exit", "q"}:
                print("\nGoodbye! 👋")
                break

            if question.lower() == "rebuild":
                print("\n🔄 Rebuilding vector database...")
                vectorstore = build_knowledge_base(force_rebuild=True)
                if vectorstore:
                    agent = create_rag_agent(vectorstore)
                    print("✓ Database rebuilt and agent reinitialized\n")
                else:
                    print("❌ Failed to rebuild database\n")
                continue

            if not question:
                continue

            # Query agent
            print("\n🤖 Gemini thinking...\n")
            response = query_with_agent(agent, question)

            print("-" * 60)
            print("💡 Answer:")
            print("-" * 60)
            print(response)
            print()
            
        except KeyboardInterrupt:
            print("\n\nGoodbye! 👋")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}\n")


if __name__ == "__main__":
    main()

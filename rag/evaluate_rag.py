
from rag.retriever import retrieve_documents


# Test questions and their expected relevant documents
test_cases = [
    {
        "question": "How should I market premium customers?",
        "expected": [
            "premium_customer.txt",
            "marketing_strategies.txt"
        ]
    },
    {
        "question": "What strategies can increase engagement for high potential customers?",
        "expected": [
            "high_potential_customer.txt",
            "marketing_strategies.txt"
        ]
    },
    {
        "question": "How should I approach budget customers?",
        "expected": [
            "budget_customer.txt",
            "marketing_strategies.txt"
        ]
    },
    {
        "question": "What strategies are suitable for high-income low-spending customers?",
        "expected": [
            "high_income_low_spending.txt",
            "marketing_strategies.txt"
        ]
    },
    {
        "question": "What marketing strategies work for regular shoppers?",
        "expected": [
            "regular_shopper.txt",
            "marketing_strategies.txt"
        ]
    }
]


K = 5

total_precision = 0
total_hits = 0
total_reciprocal_rank = 0


print("\nCUSTOMERAI - RAG EVALUATION")
print("=" * 65)


for test_number, test in enumerate(test_cases, start=1):

    question = test["question"]
    expected_documents = test["expected"]

    print("\n" + "=" * 65)
    print(f"Test {test_number}: {question}")

    results = retrieve_documents(question, k=K)

    retrieved_documents = [
        result["filename"] for result in results
    ]

    print("\nRetrieved Sources:")

    relevant_count = 0
    first_relevant_rank = 0

    for rank, result in enumerate(results, start=1):

        filename = result["filename"]
        score = result["distance"]

        is_relevant = filename in expected_documents

        if is_relevant:
            relevant_count += 1

            if first_relevant_rank == 0:
                first_relevant_rank = rank

        status = "Relevant" if is_relevant else "Not Relevant"

        print(
            f"{rank}. {filename} | "
            f"Score: {score:.4f} | {status}"
        )

    # Precision@K
    precision = relevant_count / K

    # Hit Rate
    hit = 1 if relevant_count > 0 else 0

    # Reciprocal Rank
    reciprocal_rank = (
        1 / first_relevant_rank
        if first_relevant_rank > 0
        else 0
    )

    total_precision += precision
    total_hits += hit
    total_reciprocal_rank += reciprocal_rank

    print("\nExpected Documents:", expected_documents)
    print(f"Precision@{K}: {precision:.2f}")
    print("Hit:", hit)
    print(f"Reciprocal Rank: {reciprocal_rank:.2f}")


# Calculate average evaluation metrics
number_of_tests = len(test_cases)

average_precision = total_precision / number_of_tests
hit_rate = total_hits / number_of_tests
mean_reciprocal_rank = total_reciprocal_rank / number_of_tests


print("\n" + "=" * 65)
print("FINAL RAG EVALUATION RESULTS")
print("=" * 65)

print(f"Precision@{K}: {average_precision:.2f}")
print(f"Hit Rate: {hit_rate:.2f}")
print(f"Mean Reciprocal Rank (MRR): {mean_reciprocal_rank:.2f}")

print("\nEvaluation completed successfully!")

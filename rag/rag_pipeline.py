
from rag.retriever import retrieve_documents
from rag.llm import ask_llm


def build_context(results):
    """
    Combine retrieved documents into a single context.
    """

    context = ""

    for result in results:
        context += (
            f"\nSource: {result['filename']}\n"
            f"{result['text']}\n"
        )

    return context


def ask_rag(question):
    """
    Answer questions using retrieved customer marketing knowledge.
    """

    results = retrieve_documents(question, k=2)
    context = build_context(results)

    prompt = f"""
You are CustomerAI, an AI customer marketing assistant.

Answer the user's question using the provided context.

Rules:
- Base marketing recommendations on the retrieved context.
- Do not invent customer data or business capabilities.
- Do not present assumptions as confirmed facts.
- If the context is insufficient, clearly mention this.
- Keep the answer clear and practical.

Context:
{context}

User Question:
{question}

Provide a concise answer.
"""

    answer = ask_llm(prompt)

    return answer, results


def generate_customer_recommendation(
    income,
    spending_score,
    segment
):
    """
    Generate a personalized recommendation using customer data
    and retrieved segment-specific knowledge.
    """

    question = (
        f"Marketing strategies for {segment} customers"
    )

    results = retrieve_documents(question, k=2)
    context = build_context(results)

    prompt = f"""
You are CustomerAI, an AI customer marketing assistant.

A customer has been analyzed using a K-Means clustering model.

CUSTOMER DATA:
- Annual Income: {income} k$
- Spending Score: {spending_score}/100
- Predicted Segment: {segment}

RETRIEVED MARKETING KNOWLEDGE:
{context}

Instructions:

1. Explain the customer's segment using the available data.
2. Provide 3 to 5 practical marketing recommendations.
3. Explain the business objective.

IMPORTANT:
- Annual income and spending score are the only available
  customer measurements.
- Do not assume purchase frequency, loyalty, motivation,
  purchase history, or customer preferences.
- Do not claim that the customer has already used or responded
  to any marketing offer.
- Clearly distinguish measured information from interpretation.
- Base marketing strategies on the retrieved knowledge.
- Do not invent facts about the business.

Use this format:

Customer Segment:
Recommended Strategy:
1.
2.
3.

Business Goal:

Keep the response concise and practical.
"""

    answer = ask_llm(prompt)

    return answer, results


def generate_segment_insight(
    segment,
    average_income,
    average_spending,
    customer_count
):
    """
    Generate a data-grounded business insight for a segment.
    """

    question = (
        f"Business interpretation and marketing strategies "
        f"for {segment}"
    )

    results = retrieve_documents(question, k=2)
    context = build_context(results)

    prompt = f"""
You are CustomerAI, a customer analytics assistant.

Analyze the following K-Means customer segment.

ACTUAL DATA:
- Segment: {segment}
- Average Annual Income: {average_income:.2f} k$
- Average Spending Score: {average_spending:.2f}/100
- Number of Customers: {customer_count}

RETRIEVED BUSINESS KNOWLEDGE:
{context}

Provide the following sections:

1. Customer Profile
Describe the segment using the actual statistics.

2. Business Interpretation
Explain what the income and spending score combination
may indicate.

3. Recommended Action
Suggest practical actions based on the retrieved knowledge.

IMPORTANT:
- Use the supplied statistics accurately.
- Do not invent customer behavior or purchasing history.
- Do not claim that customers are loyal, satisfied, or responsive
  unless such information is available.
- Treat business interpretations as possibilities, not proven facts.
- Do not invent additional numerical statistics.

Keep the answer concise and professional.
"""

    answer = ask_llm(prompt)

    return answer



def generate_campaign(
    segment,
    average_income,
    average_spending,
    customer_count
):
    """
    Generate a realistic marketing campaign using
    actual segment statistics and retrieved knowledge.
    """

    question = f"Marketing campaign strategies for {segment}"

    results = retrieve_documents(question, k=2)
    context = build_context(results)

    prompt = f"""
You are CustomerAI, an AI marketing campaign assistant.

Create a practical marketing campaign for this segment.

ACTUAL CUSTOMER DATA:
- Segment: {segment}
- Average Annual Income: {average_income:.2f} k$
- Average Spending Score: {average_spending:.2f}/100
- Customer Count: {customer_count}

RETRIEVED MARKETING KNOWLEDGE:
{context}

Generate:

Campaign Name:
Target Audience:
Campaign Objective:
Key Offer:
Marketing Message:
Recommended Channels:
Call to Action:

STRICT RULES:

1. Use only the supplied customer statistics.
2. Marketing ideas can be creative suggestions.
3. Never present suggested services or facilities as
   existing business capabilities.
4. Do not invent revenue targets, conversion rates,
   percentages, dates, customer quantities, or budgets.
5. Do not invent customer preferences or purchase history.
6. Do not invent staff members, personal stylists,
   account managers, or dedicated services.
7. Use placeholders such as [Campaign Date] when needed.
8. Do not guarantee business results.
9. Base the campaign on the retrieved marketing knowledge.

Keep the campaign concise, realistic, and professional.
"""

    answer = ask_llm(prompt)

    return answer


def generate_customer_insight(
    income,
    spending_score,
    segment
):
    """
    Generate an insight based only on the individual customer's
    available data.
    """

    prompt = f"""
You are CustomerAI, an AI customer analytics assistant.

Analyze this customer using the available data.

ACTUAL CUSTOMER DATA:
- Annual Income: {income} k$
- Spending Score: {spending_score}/100
- Predicted Segment: {segment}

Explain the following:

1. Customer Profile
Describe the income and spending score.

2. Segment Interpretation
Explain why the K-Means model assigned the customer
to this segment.

3. Recommended Business Action
Suggest a practical action suitable for this segment.

IMPORTANT:
- Do not invent purchase frequency, loyalty, motivation,
  preferences, or purchase history.
- Do not claim to know why the customer spends a particular amount.
- Explain that the segment is based on similarity to the
  learned K-Means cluster.
- Clearly distinguish actual measurements from interpretation.
- Keep the answer concise and practical.

"""

    return ask_llm(prompt)

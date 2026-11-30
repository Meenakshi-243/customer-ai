# CustomerAI – AI Customer Intelligence Platform

CustomerAI is an AI-powered customer intelligence platform that combines **Machine Learning, RAG, and Generative AI** to help businesses understand customer segments and generate data-grounded marketing recommendations.

The system uses **K-Means Clustering** to segment customers based on annual income and spending score. It then combines the predicted segment with a **RAG-based marketing knowledge system** to provide personalized recommendations, segment insights, and campaign ideas.

---

## 🚀 Features

### Customer Segmentation
- K-Means clustering for customer segmentation
- Uses Annual Income and Spending Score
- Automatic customer segment classification
- Dynamic segment names based on cluster profiles

### Customer Prediction
- Predict the segment of a new customer
- Display customer statistics and segment information
- Generate AI-powered marketing recommendations

### AI Marketing Assistant
- Ask natural-language questions about customer marketing
- Retrieval-Augmented Generation (RAG) pipeline
- Retrieves relevant marketing knowledge before generating responses
- Displays retrieved sources for transparency

### AI-Powered Insights
- Individual customer insights
- Segment-level business insights
- Personalized marketing recommendations
- AI-generated marketing campaigns

### Analytics Dashboard
- Interactive customer analytics
- Segment-wise statistics
- Income and spending analysis
- Visualizations using Plotly

### Prediction History
- Stores customer predictions in SQLite
- View previous predictions through the History page

### RAG Evaluation
The RAG system includes an evaluation module measuring retrieval performance using:

- Precision@5
- Hit Rate
- Mean Reciprocal Rank (MRR)

Current evaluation results:

| Metric | Result |
|---|---:|
| Precision@5 | 40% |
| Hit Rate | 100% |
| MRR | 90% |

A **100% Hit Rate** means every expected segment-specific knowledge document was retrieved within the top 5 results.

---

## 🧠 System Architecture

```text
                    Customer Data
                         │
                         ▼
                Data Preprocessing
                         │
                         ▼
                  Feature Scaling
                         │
                         ▼
                  K-Means Model
                         │
                         ▼
                Customer Segmentation
                         │
              ┌──────────┴──────────┐
              │                     │
              ▼                     ▼
       Customer Prediction      Analytics
              │
              ▼
      Segment Profile + Data
              │
              ▼
        RAG Knowledge Base
              │
              ▼
       Sentence Transformer
              │
              ▼
          FAISS Search
              │
              ▼
      Relevant Documents
              │
              ▼
        OpenRouter LLM
              │
              ▼
       Grounded AI Response
```

---

## 🔎 RAG Pipeline

CustomerAI uses Retrieval-Augmented Generation to reduce unsupported marketing recommendations.

The pipeline follows:

```text
User Question
      ↓
Query Embedding
      ↓
FAISS Similarity Search
      ↓
Relevant Marketing Documents
      ↓
Context Construction
      ↓
LLM Prompt
      ↓
AI Response
      ↓
Retrieved Sources
```

The knowledge base contains segment-specific marketing information for:

- Premium Customers
- High Potential Customers
- Budget Customers
- Regular Shoppers
- High-Income Low-Spending Customers

It also contains general customer marketing strategies.

---

## 🤖 AI Capabilities

### Customer Recommendation

The system combines:

```text
Annual Income
+
Spending Score
+
Predicted Segment
+
Retrieved Marketing Knowledge
```

to generate practical marketing recommendations.

### Segment Insight

For each segment, CustomerAI analyzes:

- Average annual income
- Average spending score
- Number of customers
- Segment characteristics

and generates a business-oriented interpretation.

### Campaign Generator

The system generates:

- Campaign name
- Target audience
- Campaign objective
- Key offer
- Marketing message
- Recommended channels
- Call to action

Campaign suggestions are grounded in the retrieved marketing knowledge and available customer statistics.

---

## 🛠️ Technologies Used

| Category | Technology |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| ML Model | K-Means Clustering |
| Web Framework | Streamlit |
| Visualization | Plotly, Matplotlib |
| Database | SQLite |
| Model Persistence | Joblib |
| Embeddings | Sentence Transformers |
| Vector Database | FAISS |
| LLM | OpenRouter |
| Environment Management | Python-dotenv |

---

## 📊 Machine Learning

CustomerAI uses **K-Means Clustering** to group customers based on:

- Annual Income
- Spending Score

The resulting clusters are interpreted using their income and spending characteristics.

### Current Segment Profiles

| Segment | Average Income | Average Spending |
|---|---:|---:|
| Regular Shopper | $55.30k | 49.52 |
| Premium Customer | $86.54k | 82.13 |
| High Potential Customer | $25.73k | 79.36 |
| High-Income Low-Spending Customer | $88.20k | 17.11 |
| Budget Customer | $26.30k | 20.91 |

> Segment names are interpretations based on income and spending score. They do not directly measure loyalty, purchase frequency, motivation, or purchase history.

---

## 📁 Project Structure

```text
customer-segmentation-ai/
│
├── app.py
├── cluster_profiles.py
├── database.py
├── model.py
│
├── mall_customers.csv
├── customers.db
├── kmeans_model.pkl
├── scaler.pkl
│
├── requirements.txt
├── .gitignore
├── README.md
│
├── images/
│
└── rag/
    ├── __init__.py
    ├── embeddings.py
    ├── vector_store.py
    ├── retriever.py
    ├── llm.py
    ├── rag_pipeline.py
    ├── evaluate_rag.py
    │
    ├── documents/
    │   ├── premium_customer.txt
    │   ├── high_potential_customer.txt
    │   ├── budget_customer.txt
    │   ├── regular_shopper.txt
    │   ├── high_income_low_spending.txt
    │   └── marketing_strategies.txt
    │
    └── data/
        ├── faiss.index
        └── metadata.json
```

---

## ▶️ How to Run

### 1. Clone the repository

```bash
git clone <your-github-repository-url>
cd customer-segmentation-ai
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure the API key

Create a `.env` file in the project root:

```env
OPENROUTER_API_KEY=your_api_key_here
```

Never commit the `.env` file to GitHub.

### 4. Run the application

```bash
streamlit run app.py
```

The application will open in the browser.

---

## 🖥️ Application Pages

### Dashboard
Provides an overview of customer segmentation and key analytics.

### Prediction
Enter customer income and spending score to:

- Predict the customer segment
- View segment information
- Generate AI marketing recommendations
- Generate customer insights

### Analytics
Explore:

- Cluster profiles
- Segment statistics
- AI-generated segment insights
- Marketing campaign generation

### History
View previous customer predictions stored in SQLite.

### Ask CustomerAI
Ask natural-language questions about customer marketing and receive answers using the RAG pipeline.

---

## 🧪 RAG Evaluation

The project includes:

```text
rag/evaluate_rag.py
```

It evaluates whether the expected knowledge documents are retrieved for different customer segment queries.

Example evaluation categories:

```text
Premium Customers
High Potential Customers
Budget Customers
High-Income Low-Spending Customers
Regular Shoppers
```

Current evaluation:

```text
Precision@5 : 0.40
Hit Rate    : 1.00
MRR         : 0.90
```

---

## 🔐 Security

API credentials are stored using environment variables rather than being hard-coded into the application.

The `.gitignore` file prevents sensitive files such as `.env` and Python cache files from being committed.

---
## 📸 Application Screenshots

## 📸 Application Screenshots

### Dashboard
![CustomerAI Dashboard](images/dashboard.png)

### Customer Prediction
![Customer Prediction](images/prediction.png)

### Analytics
![Analytics](images/analytics.png)

### Ask CustomerAI
![Ask CustomerAI](images/ask-customerai.png)

### Prediction History
![Prediction History](images/history.png)
---
## 🔮 Future Improvements

Potential future enhancements include:

- Customer purchase history integration
- Advanced customer behavior features
- Authentication and role-based access
- Cloud database integration
- Advanced recommendation models
- Automated marketing reports
- Customer lifetime value prediction
- Model monitoring and retraining
- Deployment using cloud infrastructure

---

## 🎯 Learning Outcomes

This project demonstrates practical integration of:

- Machine Learning
- Unsupervised Learning
- Data Analysis
- Streamlit Application Development
- SQL Database Management
- Vector Search
- Retrieval-Augmented Generation
- LLM APIs
- Prompt Engineering
- AI-powered Business Analytics

---

## 👩‍💻 Author

**Meenakshi Krovvidi**

B.Tech – Computer Science & Engineering (AI & ML)

PVPSIT
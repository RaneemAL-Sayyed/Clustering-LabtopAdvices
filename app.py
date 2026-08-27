from dotenv import load_dotenv
load_dotenv()

import os
from groq import Groq

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import networkx as nx
import matplotlib.pyplot as plt
import os
from groq import Groq

df = pd.read_csv("laptop_cluster_results.csv")
persona_df = pd.read_csv("cluster_persona_cards.csv")
gemini_df = pd.read_csv("gemini_cluster_summary.csv")

st.title("Smart Laptop Upgrade Advisor Portal")

st.sidebar.header("User Input")

user_profile = st.sidebar.selectbox(
    "User Profile",
    sorted(df["user_profile"].unique())
)

budget_class = st.sidebar.selectbox(
    "Budget Class",
    sorted(df["budget_class"].unique())
)

price_tier = st.sidebar.selectbox(
    "Price Tier",
    sorted(df["price_tier"].unique())
)

story_input = st.sidebar.text_area(
    "Laptop Story Description",
    "My laptop becomes slow when I open many tabs and use it for study."
)

analyze = st.sidebar.button("Analyze")

if analyze:
    st.session_state["analyzed"] = True

if st.session_state.get("analyzed", False):
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(df["clean_story"].astype(str))

    input_vector = vectorizer.transform([story_input])
    similarities = cosine_similarity(input_vector, tfidf_matrix).flatten()

    best_match_index = similarities.argmax()
    best_match = df.iloc[best_match_index]

    predicted_cluster = int(best_match["final_cluster"])

    st.subheader("Recommendation Results")

    st.write("Predicted Cluster:", predicted_cluster)
    st.write("Recommended First Upgrade:", best_match["upgrade_first"])
    st.write("Estimated Gain Class:", best_match["gain_class"])

    st.subheader("Cluster Summary")

    gemini_row = gemini_df[gemini_df["Cluster ID"] == predicted_cluster]

    if not gemini_row.empty:
        st.write(gemini_row)
    else:
        st.warning("No Gemini cluster summary found for this cluster.")

    st.subheader("Persona Card")

    persona_row = persona_df[persona_df["cluster_id"] == predicted_cluster]

    if not persona_row.empty:
        st.write(persona_row)
    else:
        st.warning("No persona card found for this cluster.")

    st.subheader("Most Similar Historical Cases")

    threshold = 0.50

    top_indices = [
        i for i, score in enumerate(similarities)
        if score >= threshold
    ]

    top_indices = sorted(top_indices, key=lambda i: similarities[i], reverse=True)

    if len(top_indices) < 5:
        top_indices = similarities.argsort()[::-1][:5]

    similar_cases = df.iloc[top_indices].copy()
    similar_cases["similarity"] = similarities[top_indices]

    st.dataframe(
        similar_cases[
            ["user_profile", "budget_class", "price_tier", "story_text", "upgrade_first", "gain_class", "similarity"]
        ]
    )
    st.subheader("Text Evidence")

    for i, (_, row) in enumerate(similar_cases.head(5).iterrows(), start=1):
        st.markdown(f"### Evidence Case {i}")
        
        st.write(f"Cluster: {row['final_cluster']}")
        
        st.write(f"Story:")
        st.write(row["story_text"])
        
        st.write(f"Recommended Upgrade: {row['upgrade_first']}")
        
        st.write("---")
    
    # -----------------------------
    # Similarity Graph
    # -----------------------------

    st.subheader("Similarity Graph")

    G = nx.Graph()

    input_node = "Input Story"
    G.add_node(input_node)

    selected_indices = list(similar_cases.index)

    for idx in selected_indices:
        case_node = f"Case {idx}"
        G.add_node(case_node)
        G.add_edge(input_node, case_node, weight=similarities[idx])

    for i in range(len(selected_indices)):
        for j in range(i + 1, len(selected_indices)):
            idx1 = selected_indices[i]
            idx2 = selected_indices[j]

            sim_score = cosine_similarity(
                tfidf_matrix[idx1],
                tfidf_matrix[idx2]
            )[0][0]

            if sim_score >= 0.50:
                G.add_edge(
                    f"Case {idx1}",
                    f"Case {idx2}",
                    weight=sim_score
                )

    fig, ax = plt.subplots(figsize=(10, 7))

    pos = nx.spring_layout(G, seed=42)

    nx.draw_networkx_nodes(G, pos, node_size=900, ax=ax)
    nx.draw_networkx_edges(G, pos, width=1.5, alpha=0.7, ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=8, ax=ax)

    edge_labels = {(u, v): f"{d['weight']:.2f}" for u, v, d in G.edges(data=True)}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=7, ax=ax)

    ax.set_title("Threshold-Based Similarity Graph")
    ax.axis("off")

    st.pyplot(fig)

    # -----------------------------
    # Graph Metrics Table
    # -----------------------------

    st.subheader("Graph Metrics Table")

    pagerank = nx.pagerank(G, weight="weight")
    degree = nx.degree_centrality(G)
    betweenness = nx.betweenness_centrality(G, weight="weight")
    closeness = nx.closeness_centrality(G)

    metrics_df = pd.DataFrame({
        "node": list(G.nodes()),
        "pagerank": [pagerank[node] for node in G.nodes()],
        "degree_centrality": [degree[node] for node in G.nodes()],
        "betweenness_centrality": [betweenness[node] for node in G.nodes()],
        "closeness_centrality": [closeness[node] for node in G.nodes()]
    })

    metrics_df = metrics_df.sort_values("pagerank", ascending=False)

    st.dataframe(metrics_df)

# -----------------------------
# Evidence-Based Chatbot
# -----------------------------

    st.subheader("Evidence-Based Chatbot")

    question = st.text_input(
        "Ask a question about the analyzed laptop cases:"
    )

    if question:

        client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

        evidence_text = ""

        for idx, row in similar_cases.head(5).iterrows():
            evidence_text += f"""
CaseID: {idx}
Cluster: {row['final_cluster']}
Story: {row['story_text']}
Recommended Upgrade: {row['upgrade_first']}
Gain Class: {row['gain_class']}
"""
    
        prompt = f"""
        
You are an evidence-based chatbot for a Smart Laptop Upgrade Advisor Portal.

Answer the user's question using ONLY the retrieved cases below.

Rules:
- Do not use outside knowledge
- Do not invent information
- If the answer is supported, give a short clear answer
- Every answer must include at least one citation in this format:
  (CaseID: X, Cluster: Y, short quote: "...")
- The short quote must come from the story text
- If the answer is not found in the retrieved cases, reply exactly:
  Not found in retrieved cases.
- Do not give general advice that is not directly stated in the retrieved cases
- Do not say "if you have..." unless this condition appears in the retrieved cases

Retrieved cases:
{evidence_text}

User question:
{question}
"""
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
            {
                    "role": "system",
                    "content": "You only answer using the provided retrieved cases."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.2,
            max_tokens=300
        )

        st.write(response.choices[0].message.content)
    

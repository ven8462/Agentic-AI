import os
from pathlib import Path
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from job_rag_system import JobRAGSystem, MEMORY_PATH
from chat_bot import chat_panel

load_dotenv()
st.set_page_config(page_title="Job Application RAG", page_icon="🧭", layout="wide")

# Sidebar: Setup and Profile
with st.sidebar:
    st.header("Setup")
    default_path = "findwork_jobs_embeddings.csv"
    embeddings_path = st.text_input("Embeddings CSV path", value=default_path)

    if st.button("Initialize / Reload", use_container_width=True):
        try:
            st.session_state["rag"] = JobRAGSystem(embeddings_path)
            st.success("RAG system initialized.")
        except Exception as e:
            st.error(f"Failed to initialize: {e}")

    st.divider()
    st.header("Profile")
    rag = st.session_state.get("rag")
    if rag:
        profile = rag.memory.get_user_profile()
        name = st.text_input("Name", value=profile.get("name", ""))
        email = st.text_input("Email", value=profile.get("email", ""))
        phone = st.text_input("Phone", value=profile.get("phone", ""))
        linkedin = st.text_input("LinkedIn", value=profile.get("linkedin", ""))
        years = st.number_input(
            "Years of experience",
            min_value=0,
            max_value=100,
            value=int(profile.get("years_experience", 0)),
        )
        title = st.text_input("Current title", value=profile.get("current_title", ""))
        skills_raw = ", ".join(profile.get("key_skills", []))
        skills_raw = st.text_input("Key skills (comma-separated)", value=skills_raw)

        if st.button("Save Profile", use_container_width=True):
            skills = [s.strip() for s in skills_raw.split(",")] if skills_raw else []
            rag.update_user_profile(
                {
                    "name": name,
                    "email": email,
                    "phone": phone,
                    "linkedin": linkedin,
                    "years_experience": years,
                    "current_title": title,
                    "key_skills": skills,
                }
            )
            st.success("Profile saved to memory.json")

        st.divider()
        st.header("Preferences")
        prefs = rag.memory.prefs()
        tone = st.text_input("Tone", value=prefs.get("tone", "professional, warm, concise"))
        cover_len = st.slider(
            "Target cover letter words",
            150,
            600,
            int(prefs.get("cover_length_words", 350)),
            step=10,
        )
        top_k = st.slider("Top K (search limit)", 1, 20, int(prefs.get("top_k", 5)))
        thresh = st.slider(
            "Similarity threshold", 0.0, 1.0, float(prefs.get("similarity_threshold", 0.30)), 0.01
        )

        if st.button("Save Preferences", use_container_width=True):
            rag.memory.data["preferences"].update(
                {
                    "tone": tone,
                    "cover_length_words": int(cover_len),
                    "top_k": int(top_k),
                    "similarity_threshold": float(thresh),
                }
            )
            rag.memory.save()
            st.success("Preferences updated.")

st.title("Job Application RAG")

# Guard: require RAG initialized
rag = st.session_state.get("rag")
if not rag:
    st.info("Enter your embeddings CSV path in the sidebar and click Initialize.")
    st.stop()

tabs = st.tabs(["Search & Apply", "Chatbot", "History"])

# Tab 1: Search & Apply (kept as before)
with tabs[0]:
    st.subheader("Search and Apply")

    with st.expander("Dataset statistics", expanded=True):
        df = rag.df
        c1, c2, c3 = st.columns(3)
        c1.metric("Chunks", len(df))
        c2.metric("Unique jobs", int(df["job_id"].nunique()))
        c3.metric("Companies", int(df["company_name"].nunique()))
        st.caption("Preview")
        st.dataframe(df.head(10), use_container_width=True, height=300)

    company = st.text_input("Company name", value="Google")
    if st.button("Search", type="primary"):
        with st.spinner("Searching..."):
            results = rag.search_by_company(company)
            st.session_state["search_results"] = results
            if results.empty:
                st.warning("No positions found.")
            else:
                st.success(f"Found {len(results)} positions.")

    results = st.session_state.get("search_results")
    if isinstance(results, pd.DataFrame) and not results.empty:
        st.write("Select a position:")
        options = []
        labels = []
        for _, row in results.iterrows():
            options.append(row["job_id"])
            labels.append(f"{row['role']} — {row['company_name']} — {str(row.get('text',''))[:80]}...")
        selected = st.selectbox(
            "Positions", options=options, format_func=lambda x: labels[options.index(x)]
        )

        if st.button("Generate cover letter", type="primary"):
            with st.spinner("Generating cover letter..."):
                job = rag.get_job_details(selected)
                if not job:
                    st.error("Could not load job details.")
                else:
                    letter = rag.generate_cover_letter(job, use_web=True)
                    st.session_state["current_letter"] = letter
                    st.session_state["current_job"] = job
                    # Sync chatbot context
                    if "chat" in st.session_state:
                        st.session_state.chat.current_job_id = selected
                        st.session_state.chat.current_letter = letter
                    st.success("Cover letter generated.")

    letter = st.session_state.get("current_letter")
    job = st.session_state.get("current_job")
    if letter and job:
        st.subheader("Generated cover letter")
        st.markdown(letter.replace("• ", "- "))  # nicer bullets in Markdown
        with st.expander("Edit letter (optional)"):
            edited = st.text_area("Edit", value=letter, height=400)
            if st.button("Use edited text"):
                st.session_state["current_letter"] = edited
                if "chat" in st.session_state:
                    st.session_state.chat.current_letter = edited
                st.success("Updated.")

        if st.button("Save letter to file"):
            path = rag.save_application(job, st.session_state["current_letter"])
            st.success(f"Saved: {path}")
            st.balloons()

# Tab 2: Chatbot (new, adds to existing functionality)
with tabs[1]:
    chat_panel(rag)

# Tab 3: History (unchanged)
with tabs[2]:
    st.subheader("Recent applications")
    history = rag.get_history()
    if history:
        dfh = pd.DataFrame(history).sort_values("timestamp", ascending=False).head(50)
        st.dataframe(dfh, use_container_width=True, height=350)
    else:
        st.caption("No applications yet.")
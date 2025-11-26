# chat_bot.py
# Chatbot that handles BOTH local RAG jobs and external Web jobs.
#
# Capabilities:
# - Local RAG: Search and select from your CSV.
# - Web RAG: "analyze <url>" -> scrapes text -> ready to generate letter.
# - Auto-Search: "Is Google hiring?" -> searches web.
# - Generate/Edit/Save: Works for both local and web jobs.

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any
import re
import requests
from bs4 import BeautifulSoup

import streamlit as st
from openai import OpenAI

# Import your existing system
from job_rag_system import (
    JobRAGSystem,
    ddg_search,
    SYSTEM_PROMPT_GENERAL,
    SYSTEM_PROMPT_EDITOR,
)

client = OpenAI()

# --- 1. Enhanced Chat Memory ---

@dataclass
class ChatMemory:
    messages: List[Dict[str, str]] = field(default_factory=list)
    # If a user selects a local job
    current_job_id: Optional[str] = None
    # If a user provides a URL or external text, we build a temporary job object here
    # Structure: {"company_name": str, "role": str, "full_description": str, "job_id": "external"}
    current_job_details: Optional[Dict[str, Any]] = None
    current_letter: Optional[str] = None


SYSTEM_BOOT = (
    SYSTEM_PROMPT_GENERAL
    + "\n\nCOMMANDS:\n"
    "- search company <name> (Local DB)\n"
    "- select job <id> (Local DB)\n"
    "- analyze <url> (Read job from web link)\n"
    "- set description <paste text> (Manual context)\n"
    "- generate letter\n"
    "- edit letter <instruction>\n"
    "- save letter\n"
    "- web search <query>\n"
)

# --- 2. Web Scraper Helper ---

def scrape_url_content(url: str) -> str:
    """Simple scraper to get text from a job posting URL."""
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        resp = requests.get(url, headers=headers, timeout=10)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        
        # Remove script and style elements
        for script in soup(["script", "style", "nav", "footer"]):
            script.decompose()
            
        text = soup.get_text(separator="\n")
        # Clean up whitespace
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        text = '\n'.join(chunk for chunk in chunks if chunk)
        return text[:10000] # Limit chars to fit context window
    except Exception as e:
        return f"Error reading URL: {str(e)}"

# --- 3. Hiring Intent Logic (unchanged) ---

HIRING_KEYWORDS = [
    "hiring", "openings", "vacancies", "recruiting", "jobs", "positions", "roles",
    "any openings", "currently hiring", "now hiring"
]

def infer_hiring_intent(text: str) -> Optional[str]:
    t = text.strip().lower()
    if any(k in t for k in HIRING_KEYWORDS) or (t.startswith("is ") and " hiring" in t):
        # Simple extraction logic
        clean = re.sub(r"[?!]", "", text)
        clean = re.sub(r"(?i)\b(is|are|does|do)\b", "", clean)
        clean = re.sub(r"(?i)\b(hiring|have|jobs|openings)\b", "", clean)
        clean = re.sub(r"(?i)\b(currently|now|any)\b", "", clean).strip()
        return clean if len(clean) > 2 else None
    return None

# --- 4. Session State ---

def init_chat_state():
    if "chat" not in st.session_state:
        st.session_state.chat = ChatMemory(
            messages=[{"role": "system", "content": SYSTEM_BOOT}]
        )

def add_user(msg: str):
    st.session_state.chat.messages.append({"role": "user", "content": msg})

def add_assistant(msg: str):
    st.session_state.chat.messages.append({"role": "assistant", "content": msg})

def _mk_links_md(results: List[Dict[str, str]]) -> str:
    if not results:
        return "- No links found."
    lines = []
    for r in results[:8]:
        title = r.get("title", "Result")
        url = r.get("url", "")
        lines.append(f"- [{title}]({url})")
    return "\n".join(lines)

# --- 5. Enhanced Command Router ---

def route_command(rag: JobRAGSystem, text: str) -> Optional[str]:
    t = text.strip()
    tl = t.lower()

    # A) Search Local DB
    if tl.startswith("search company "):
        company = t.split(" ", 2)[-1]
        results = rag.search_by_company(company)
        if results.empty:
            return f"No jobs found locally for '{company}'. Try 'web search {company} jobs'."
        out = [f"*Local Jobs for {company}*"]
        for _, row in results.head(5).iterrows():
            out.append(f"- {row['role']} | ID: {row['job_id']}")
        out.append("\nReply: `select job <id>`")
        return "\n".join(out)

    # B) Select Local Job
    if tl.startswith("select job "):
        job_id = t.split(" ", 2)[-1].strip()
        job = rag.get_job_details(job_id)
        if not job:
            return f"Could not find local job '{job_id}'."
        
        # Set state
        st.session_state.chat.current_job_id = job_id
        st.session_state.chat.current_job_details = job
        
        return (f"✅ Selected local job: **{job['role']}** at {job['company_name']}.\n"
                "Reply `generate letter` to start.")

    # C) Analyze URL (New Feature: Web RAG)
    if tl.startswith("analyze http"):
        url = t.split(" ", 1)[-1].strip()
        content = scrape_url_content(url)
        
        if "Error" in content:
            return f"❌ {content}"
        
        # We need to infer Role/Company from the scraped text using OpenAI to structure it
        prompt = f"Extract 'Role' and 'Company' from this job text. Return format: Role | Company\n\nTEXT: {content[:1000]}"
        try:
            meta = client.chat.completions.create(
                model="gpt-4o-mini", # or gpt-3.5-turbo
                messages=[{"role": "user", "content": prompt}]
            ).choices[0].message.content
            
            if "|" in meta:
                role, comp_name = meta.split("|", 1)
            else:
                role, comp_name = "Unknown Role", "Unknown Company"
        except:
            role, comp_name = "Web Role", "Web Company"

        # Create a "Virtual" Job Object
        virtual_job = {
            "job_id": "external_web",
            "company_name": comp_name.strip(),
            "role": role.strip(),
            "full_description": content,
            "num_chunks": 1
        }
        
        st.session_state.chat.current_job_id = "external_web"
        st.session_state.chat.current_job_details = virtual_job
        
        return (f"✅ Read content from URL.\n"
                f"**Role:** {virtual_job['role']}\n"
                f"**Company:** {virtual_job['company_name']}\n\n"
                "Reply `generate letter` to write the application.")

    # D) Manual Paste (New Feature)
    if tl.startswith("set description"):
        desc = t.split(" ", 2)[-1]
        virtual_job = {
            "job_id": "manual_paste",
            "company_name": "Target Company",
            "role": "Target Role",
            "full_description": desc,
            "num_chunks": 1
        }
        st.session_state.chat.current_job_id = "manual_paste"
        st.session_state.chat.current_job_details = virtual_job
        return "✅ Job description set manually. Reply `generate letter`."

    # E) Generate Letter (Works for both Local and Web)
    if tl.startswith("generate letter") or tl.startswith("write letter"):
        job = st.session_state.chat.current_job_details
        if not job:
            return "❌ No job context selected. Use `select job <id>`, `analyze <url>`, or `set description <text>` first."
        
        with st.spinner("Writing letter..."):
            # Reuse the robust logic from RAG system
            letter = rag.generate_cover_letter(job, use_web=True)
            st.session_state.chat.current_letter = letter
        
        return letter

    # F) Save Letter
    if tl.startswith("save letter"):
        job = st.session_state.chat.current_job_details
        letter = st.session_state.chat.current_letter
        if not job or not letter:
            return "Nothing to save. Generate a letter first."
        path = rag.save_application(job, letter)
        return f"💾 Saved to: `{path}`"

    # G) Edit Letter
    if tl.startswith("edit letter") or tl.startswith("revise"):
        letter = st.session_state.chat.current_letter
        if not letter:
            return "No letter loaded to edit."
        
        parts = t.split(" ", 2)
        instr = parts[2] if len(parts) > 2 else "Make it better"
        
        with st.spinner("Editing..."):
            comp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT_EDITOR},
                    {"role": "user", "content": f"Original:\n{letter}\n\nInstruction: {instr}"},
                ],
                temperature=0.3
            )
            new_letter = comp.choices[0].message.content
            st.session_state.chat.current_letter = new_letter
        return new_letter

    # H) Manual Web Search
    if tl.startswith("web search ") or tl.startswith("google "):
        query = t.split(" ", 2)[-1].strip()
        links = ddg_search(query, limit=5)
        return f"**Web Results for:** _{query}_\n\n{_mk_links_md(links)}\n\n_Tip: Copy a link and reply 'analyze <url>' to use it._"

    return None

# --- 6. Main UI ---

def chat_panel(rag: JobRAGSystem):
    st.header("🤖 Job Assistant (RAG + Web)")
    init_chat_state()

    # Display History
    for m in st.session_state.chat.messages:
        if m["role"] == "assistant":
            st.markdown(m["content"])
        elif m["role"] == "user":
            st.markdown(f"**You:** {m['content']}")

    # Input Box
    text = st.chat_input("Ex: Is BCG hiring? OR search company Apple")
    if not text:
        return

    add_user(text)

    # 1. Check for Auto-Search Intent (e.g., "Is Tesla hiring?")
    company_intent = infer_hiring_intent(text)
    if company_intent and not any(text.lower().startswith(c) for c in ["web search", "search company"]):
        # Perform auto web search
        query = f"{company_intent} careers jobs"
        links = ddg_search(query, limit=5)
        msg = (f"🔎 **I checked the web for {company_intent}.**\n\n"
               f"{_mk_links_md(links)}\n\n"
               "👉 **To apply:** Copy a link above and reply `analyze <url>`.")
        add_assistant(msg)
        st.rerun()
        return

    # 2. Check Standard Commands
    response = route_command(rag, text)
    if response:
        add_assistant(response)
        st.rerun()
        return

    # 3. Fallback: Chatbot conversation
    # Provide context if we have a job loaded
    job_ctx = "No specific job loaded."
    if st.session_state.chat.current_job_details:
        jd = st.session_state.chat.current_job_details
        job_ctx = f"Active Job: {jd['role']} at {jd['company_name']}."

    try:
        comp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": SYSTEM_BOOT},
                {"role": "system", "content": f"Current Context: {job_ctx}"},
                *st.session_state.chat.messages[-6:] # Keep context short
            ]
        )
        add_assistant(comp.choices[0].message.content)
    except Exception as e:
        add_assistant(f"Error: {str(e)}")
    
    st.rerun()
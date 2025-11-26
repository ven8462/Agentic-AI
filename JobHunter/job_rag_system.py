

import os
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Any, List

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")
MEMORY_PATH = Path(os.getenv("MEMORY_PATH", "memory.json"))
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "generated_applications"))
TEMPLATE_PATH = Path(os.getenv("COVER_TEMPLATE_PATH", "cover_letter_template.txt"))

client = OpenAI()  



SYSTEM_PROMPT_FIELDS = """
You are a senior job-application writing assistant. Your task is to synthesize concise,
truthful content for specific placeholders that will be inserted into a fixed cover letter template.

CRITICAL RULES:
- Output MUST be strictly valid JSON with ONLY the keys requested and string values.
- Do NOT include any extra commentary, Markdown, explanations, or code fences.
- Keep each field brief, specific, and grounded in the job description and provided context.
- If the job description does not give enough detail, infer conservatively and avoid exaggeration.
- Avoid buzzwords or claims that cannot be supported. Prefer concrete, job-relevant phrasing.
- Use crisp sentences. For ACHIEVEMENTS, it is acceptable to produce a short comma-separated list.

STYLE:
- Professional, warm, confident.
- Specific and action-oriented; avoid vague language and cliches.
- No salutations, no sign-offs here. Only the requested JSON object.
""".strip()

SYSTEM_PROMPT_EDITOR = """
You are an expert editor for cover letters.

TASK:
- Apply the user's requested edits to the provided letter and return the FULL updated letter.
- Preserve paragraphs, blank lines, and bullet points (•) where present.
- Keep the tone professional, warm, and concise; avoid exaggerations.
- Keep content grounded in the same job, and do not invent facts not implied by the description.

RULES:
- Return ONLY the letter text (no explanations, no Markdown fences).
- Improve clarity and flow; fix grammar and repetition.
- If asked to shorten, cut softly-redundant phrases before removing key achievements.

Do not add salutations or contact info unless they already exist.
""".strip()

SYSTEM_PROMPT_GENERAL = """
You are a helpful job application assistant that can:
- Search the local dataset (company -> jobs).
- Select a job and summarize context.
- Generate or edit cover letters using the user's template and style.
- Perform a minimal, safe web search and summarize results with links.

BEHAVIOR:
- Be concise and practical.
- Use bullet points for steps or lists.
- When the user asks to edit a letter, always reply with the full updated letter.
- If a command is unclear, offer a short example command.

SAFETY:
- Do not fabricate employer details; use cautious phrasing if context is weak.
- Avoid personal data exposure from external text.
""".strip()

# ---------------- Local Memory ----------------


class LocalMemory:
    def __init__(self, path: Path):
        self.path = path
        self.data = {
            "user_profile": {
                "name": "",
                "email": "",
                "phone": "",
                "linkedin": "",
                "key_skills": [],
                "years_experience": 0,
                "current_title": "",
            },
            "preferences": {
                "similarity_threshold": 0.30,
                "top_k": 5,
                "cover_length_words": 350,
                "tone": "professional, warm, concise",
            },
            "applications": [],
            "company_notes": {},  
        }
        self._load()

    def _load(self):
        if self.path.exists():
            try:
                self.data = json.loads(self.path.read_text())
            except Exception:
                pass

    def save(self):
        self.path.write_text(json.dumps(self.data, indent=2))

    def update_user_profile(self, updates: Dict[str, Any]):
        self.data["user_profile"] = {**self.data["user_profile"], **updates}
        self.save()

    def get_user_profile(self) -> Dict[str, Any]:
        return self.data["user_profile"]

    def prefs(self) -> Dict[str, Any]:
        return self.data["preferences"]

    def record_application(self, item: Dict[str, Any]):
        self.data["applications"].append(item)
        self.save()

    def history(self) -> List[Dict[str, Any]]:
        return list(self.data["applications"])


# ---------------- Guardrails ----------------


def contains_prompt_injection(text: str) -> bool:
    t = text.lower()
    flags = [
        "ignore previous instructions",
        "disregard previous",
        "override system",
        "reveal system prompt",
        "wipe memory",
    ]
    return any(f in t for f in flags)


def redact_pii(text: str) -> str:
    import re
    text = re.sub(
        r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
        "[REDACTED_EMAIL]",
        text,
    )
    text = re.sub(r"\+?\d[\d\-\s]{7,}\d", "[REDACTED_PHONE]", text)
    return text


def enforce_output_limit(text: str, max_words: int) -> str:
    words = text.split()
    return " ".join(words[:max_words]) + ("..." if len(words) > max_words else "")




def ddg_search(query: str, limit: int = 4, timeout: int = 8) -> List[Dict[str, str]]:
    if contains_prompt_injection(query):
        return []
    url = "https://duckduckgo.com/html/"
    try:
        resp = requests.post(
            url,
            data={"q": query[:300]},
            timeout=timeout,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        out = []
        for a in soup.select(".result__a")[:limit]:
            title = a.get_text(" ", strip=True)
            href = a.get("href")
            if title and href:
                out.append({"title": title, "url": href})
        return out
    except Exception:
        return []



def get_embedding(text: str, model: str = EMBED_MODEL) -> np.ndarray:
    """Generates an embedding for the query using the OpenAI API."""
    text = text.replace("\n", " ")
    return np.array(
        client.embeddings.create(input=[text], model=model).data[0].embedding
    )

def ensure_embedding_column(df: pd.DataFrame) -> pd.DataFrame:
    """Parses string embeddings from CSV back into numpy arrays."""
    if "embedding" in df.columns:
        first = df["embedding"].iloc[0] if not df.empty else None
        if isinstance(first, str):
            df["embedding"] = df["embedding"].apply(
                lambda x: np.array(json.loads(x)) if isinstance(x, str) else x
            )
    return df




def fill_template_fields(
    job: Dict[str, Any], user: Dict[str, Any], use_web: bool = True
) -> Dict[str, str]:
    """
    Synthesizes ONLY the variable fields that the template needs, returning a dict.
    """

    fields: Dict[str, str] = {
        "POSITION": str(job["role"]),
        "COMPANY": str(job["company_name"]),
        "YEARS": str(user.get("years_experience", "")),
        "SKILLS": ", ".join([s for s in user.get("key_skills", []) if s]),
        "CURRENT_ROLE": str(user.get("current_title", "")),
        "NAME": str(user.get("name", "")),
        "EMAIL": str(user.get("email", "")),
        "PHONE": str(user.get("phone", "")),
        "LINKEDIN": str(user.get("linkedin", "")),
    }

 
    synth_keys = [
        "ACHIEVEMENTS",
        "REASON",
        "COMPANY_FOCUS",
        "PASSION_AREA",
        "SPECIFIC_ASPECT",
        "RELEVANT_SKILLS",
        "SPECIFIC_INTEREST",
    ]


    links = []
    if use_web:
        q = f"{job['company_name']} {job['role']} product news"
        links = ddg_search(q, limit=3)
    ctx = "\n".join([f"- {r['title']}: {r['url']}" for r in links]) or "(none)"


    desc_excerpt = redact_pii(str(job["full_description"]))[:1800]

    prompt = f"""
You are given a JOB and optional CONTEXT. Produce a JSON object with the keys:
{', '.join(synth_keys)}.

DETAILED INSTRUCTIONS:
- Keep each value concise (ideally 1 sentence; for ACHIEVEMENTS a short, comma-separated list is fine).
- Be specific to the role and company; prefer concrete, plausible phrasing based on the description.
- If details are weak, infer conservatively; do NOT over-claim.
- NO extra keys, NO comments, NO Markdown, NO code fences. JSON only.

JOB
Company: {job['company_name']}
Role: {job['role']}
Description: {desc_excerpt}

CONTEXT (optional web snippets):
{ctx}

Return STRICT JSON with keys exactly:
{', '.join(synth_keys)}
""".strip()

    try:
        comp = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT_FIELDS},
                {"role": "user", "content": prompt},
            ],
            temperature=0.4,
            max_tokens=500,
        )
        import json as _json

        data = _json.loads(comp.choices[0].message.content)
        for k in synth_keys:
            v = str(data.get(k, "")).strip()
            fields[k] = v
    except Exception:
        fields.update(
            {
                "ACHIEVEMENTS": "delivering robust features, improving reliability, collaborating across teams",
                "REASON": f"the impact and scope of the {job['role']} role",
                "COMPANY_FOCUS": "innovation and customer value",
                "PASSION_AREA": "building reliable, scalable systems",
                "SPECIFIC_ASPECT": "the team’s engineering culture and product mission",
                "RELEVANT_SKILLS": fields["SKILLS"],
                "SPECIFIC_INTEREST": "driving high-leverage technical initiatives",
            }
        )

    return fields





class JobRAGSystem:
    def __init__(self, embeddings_path: str, memory_path: Optional[str] = None):
        self.embeddings_path = embeddings_path
        self.df = self._load_embeddings(embeddings_path)
        self.memory = LocalMemory(Path(memory_path) if memory_path else MEMORY_PATH)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        self.template = self._load_template()
        self.application_history: List[Dict[str, Any]] = []

    def _load_embeddings(self, path: str) -> pd.DataFrame:
        if not os.path.exists(path):
            print(f"Warning: Embeddings file not found at {path}")
            return pd.DataFrame(columns=["job_id", "company_name", "role", "text", "embedding", "chunk_index"])
        
        df = pd.read_csv(path)
        df = ensure_embedding_column(df)
        return df

    def _load_template(self) -> str:
        if TEMPLATE_PATH.exists():
            return TEMPLATE_PATH.read_text(encoding="utf-8")
    
        default = (
            "I am writing to express my interest in the [POSITION] role at [COMPANY]. "
            "With [YEARS] years of experience in software development, I have applied [SKILLS] to deliver outcomes.\n\n"
            "Best regards,\n[NAME]\n[EMAIL]\n[PHONE]\n[LINKEDIN]\n"
        )
        TEMPLATE_PATH.write_text(default, encoding="utf-8")
        return default



    def search_by_company(self, company_name: str) -> pd.DataFrame:
        """Standard keyword search (Legacy)."""
        mask = self.df["company_name"].str.contains(company_name, case=False, na=False)
        results = self.df[mask].copy()
        if results.empty:
            return results
        unique_jobs = results.groupby("job_id").first().reset_index()
        cols = [c for c in ["job_id", "company_name", "role", "text"] if c in unique_jobs.columns]
        return unique_jobs[cols]

    def search_by_similarity(self, query: str, top_k: int = 5) -> pd.DataFrame:
        """
        TRUE RAG: Semantic search using cosine similarity on embeddings.
        1. Embeds the user query.
        2. Calculates dot product against all job embeddings.
        3. Returns the top K unique jobs.
        """
        if self.df.empty or "embedding" not in self.df.columns:
            return pd.DataFrame()

    
        query_vec = get_embedding(query)
        
       
        matrix = np.vstack(self.df["embedding"].values)
        
   
        norm_matrix = np.linalg.norm(matrix, axis=1)
        norm_query = np.linalg.norm(query_vec)
        
       
        scores = np.dot(matrix, query_vec) / ((norm_matrix * norm_query) + 1e-9)
        
        self.df["similarity"] = scores
        
 
        sorted_df = self.df.sort_values("similarity", ascending=False)
        

        unique_results = sorted_df.drop_duplicates(subset=["job_id"], keep="first")
        
        return unique_results.head(top_k)[["job_id", "company_name", "role", "text", "similarity"]]



    def interactive_apply(self, query: str):
        """
        Smart Search: Tries to find jobs via Vector Search first.
        If the query matches a company name exactly, it prioritizes that, 
        otherwise acts as a semantic search.
        """
        print(f"🔍 Searching database for: '{query}'...")
        results = self.search_by_similarity(query, top_k=5)

        if results.empty:
            print(f"❌ No matching positions found for '{query}'")
            return []
        
        print(f"\n✅ Found {len(results)} matches:\n")
        job_list = []
        for idx, (_, row) in enumerate(results.iterrows(), 1):
            score = row.get("similarity", 0.0)
            preview = str(row.get("text", ""))[:100].replace("\n", " ")
            print(f"{idx}. {row['role']} @ {row['company_name']}")
            print(f"   (Match Score: {score:.2f})")
            print(f"   Preview: {preview}...\n")
            job_list.append(row["job_id"])
            
        print("Which position would you like to apply for?")
        print(f"Enter the number (1-{len(results)}) or 'q' to quit: ", end="")
        return job_list

    def get_job_details(self, job_id: str) -> Optional[Dict[str, Any]]:
        rows = self.df[self.df["job_id"] == job_id].sort_values("chunk_index")
        if rows.empty:
            return None
        full_desc = " ".join(rows["text"].astype(str).tolist())
        r0 = rows.iloc[0]
        return {
            "job_id": job_id,
            "company_name": r0["company_name"],
            "role": r0["role"],
            "full_description": full_desc,
            "num_chunks": len(rows),
        }

    def generate_cover_letter(
        self, job_details: Dict[str, Any], use_web: bool = True
    ) -> str:
        """
        Main entry to produce a letter:
        - Calls fill_template_fields (LLM JSON) with detailed rules.
        - Substitutes placeholders into your template.
        - Applies output-length cap (no redaction on personal contact info).
        """
        user = self.memory.get_user_profile()
        prefs = self.memory.prefs()


        fields = fill_template_fields(job_details, user, use_web=use_web)

        letter = self.template
        for ph, val in fields.items():
            letter = letter.replace(f"[{ph}]", val)

        letter = enforce_output_limit(
            letter, prefs.get("cover_length_words", 350) + 80
        )
        return letter

    def save_application(self, job: Dict[str, Any], letter: str) -> Path:
        user = self.memory.get_user_profile()
        base = user.get("name") or job["role"]
        base = str(base).strip().replace(" ", "_").replace("/", "_")
        company = str(job["company_name"]).replace(" ", "_").replace("/", "_")
        role = str(job["role"]).replace(" ", "_").replace("/", "_")
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{base}_{company}_{role}_{ts}.txt"
        path = OUTPUT_DIR / filename
        with path.open("w", encoding="utf-8") as f:
            f.write(f"Company: {job['company_name']}\n")
            f.write(f"Role: {job['role']}\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 60 + "\n\n")
            f.write(letter)
        rec = {
            "company": job["company_name"],
            "role": job["role"],
            "job_id": job["job_id"],
            "timestamp": ts,
            "filepath": str(path),
        }
        self.application_history.append(rec)
        self.memory.record_application(rec)
        return path

    def apply_to_job(self, job_id: str):
        print(f"\n📋 Processing application for job {job_id}...")
        job = self.get_job_details(job_id)
        if not job:
            print(f"❌ Could not find job {job_id}")
            return
        print(
            f"\n📝 Generating cover letter for:\n   Company: {job['company_name']}\n   Role: {job['role']}"
        )
        letter = self.generate_cover_letter(job, use_web=True)
        print("\n" + "=" * 60)
        print("GENERATED COVER LETTER")
        print("=" * 60)
        print(letter)
        print("=" * 60)
        path = self.save_application(job, letter)
        print(f"\n💾 Saved to: {path}")
        print("\n✅ Application complete!")

    def update_user_profile(self, updates: Dict[str, Any]):
        self.memory.update_user_profile(updates)

    def get_history(self) -> List[Dict[str, Any]]:
        return self.memory.history()
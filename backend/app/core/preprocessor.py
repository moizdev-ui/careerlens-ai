"""Text extraction, normalisation, skill extraction and experience parsing."""

from __future__ import annotations

import re
from datetime import date

import pymupdf as fitz  # PyMuPDF

SKILL_TAXONOMY: dict[str, list[str]] = {
    "python": ["python"],
    "java": ["java"],
    "javascript": ["javascript", "js"],
    "typescript": ["typescript"],
    "c++": ["cpp"],
    "c#": ["csharp"],
    "go": ["golang"],
    "rust": ["rust"],
    "sql": ["sql"],
    "r": ["r programming"],
    "scala": ["scala"],
    "bash": ["bash", "shell scripting"],
    "html": ["html", "html5"],
    "css": ["css", "css3"],
    "vue.js": ["vue", "vuejs", "vue.js"],
    "react": ["react", "reactjs", "react.js"],
    "angular": ["angular"],
    "node.js": ["node", "nodejs", "node.js"],
    "express": ["express", "expressjs"],
    "django": ["django"],
    "flask": ["flask"],
    "fastapi": ["fastapi"],
    "spring": ["spring", "spring boot"],
    ".net": ["dotnet", ".net"],
    "postgresql": ["postgresql", "postgres"],
    "mysql": ["mysql"],
    "mongodb": ["mongodb", "mongo"],
    "redis": ["redis"],
    "elasticsearch": ["elasticsearch"],
    "oracle": ["oracle database"],
    "aws": ["aws", "amazon web services"],
    "azure": ["azure"],
    "gcp": ["gcp", "google cloud"],
    "docker": ["docker"],
    "kubernetes": ["kubernetes", "k8s"],
    "terraform": ["terraform"],
    "ansible": ["ansible"],
    "jenkins": ["jenkins"],
    "ci/cd": ["ci/cd", "cicd", "continuous integration"],
    "linux": ["linux", "unix"],
    "git": ["git", "github", "gitlab"],
    "mlops": ["mlops"],
    "numpy": ["numpy"],
    "pandas": ["pandas"],
    "scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
    "matplotlib": ["matplotlib"],
    "tensorflow": ["tensorflow"],
    "pytorch": ["pytorch", "torch"],
    "keras": ["keras"],
    "machine learning": ["machine learning"],
    "deep learning": ["deep learning"],
    "nlp": ["nlp", "natural language processing"],
    "computer vision": ["computer vision"],
    "data analysis": ["data analysis", "data analytics"],
    "data visualization": ["data visualization", "data visualisation"],
    "statistics": ["statistics", "statistical analysis"],
    "spark": ["spark", "apache spark", "pyspark"],
    "hadoop": ["hadoop"],
    "airflow": ["airflow", "apache airflow"],
    "kafka": ["kafka"],
    "tableau": ["tableau"],
    "power bi": ["power bi", "powerbi"],
    "excel": ["excel", "microsoft excel"],
    "rest api": ["rest api", "restful", "rest apis"],
    "graphql": ["graphql"],
    "microservices": ["microservices"],
    "agile": ["agile", "scrum"],
    "project management": ["project management", "project manager"],
    "budgeting & forecasting": ["budgeting", "forecasting"],
    "risk & compliance": ["risk management", "compliance", "risk and compliance"],
    "financial analysis": ["financial analysis", "financial modeling"],
    "accounting": ["accounting", "bookkeeping"],
    "sales": ["sales", "business development"],
    "crm": ["crm", "salesforce"],
    "recruiting": ["recruiting", "recruitment", "talent acquisition"],
    "employee relations": ["employee relations"],
    "communication": ["communication skills", "stakeholder communication"],
    "leadership": ["leadership", "team leadership"],
    "product management": ["product management", "product owner"],
    "ux design": ["ux design", "user experience"],
    "figma": ["figma"],
    "seo": ["seo", "search engine optimization"],
    "digital marketing": ["digital marketing", "marketing"],
    "cybersecurity": ["cybersecurity", "information security"],
    "networking": ["networking", "tcp/ip"],
    "testing": ["unit testing", "qa testing", "test automation"],
    "selenium": ["selenium"],
    "jira": ["jira"],
    "data engineering": ["data engineering", "etl"],
    "data modeling": ["data modeling", "data modelling"],
    "llm": ["llm", "large language model"],
    "prompt engineering": ["prompt engineering"],
    "hugging face": ["hugging face", "huggingface"],
    "opencv": ["opencv"],
    "julia": ["julia"],
    "php": ["php"],
    "ruby": ["ruby on rails", "ruby"],
}

_CANONICAL_SKILLS = sorted(SKILL_TAXONOMY)

_STOPWORDS = frozenset(
    """a an and are as at be been but by can could did do does for from had has have
    he her his i if in into is it its just me more most my no nor not of on or our
    out over she so some such than that the their them then there these they this
    those through to too under up very was we were what when where which while who
    will with would you your""".split()
)

_URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
_EMAIL_RE = re.compile(r"\S+@\S+")
_TOKEN_RE = re.compile(r"[a-z0-9+#./]+")
_YEARS_RE = re.compile(r"(\d{1,2}(?:\.\d)?)\s*\+?\s*(?:years?|yrs?)", re.IGNORECASE)
_RANGE_RE = re.compile(r"((?:19|20)\d{2})\s*(?:-|–|to|until|present|current)\s*((?:19|20)\d{2}|present|current|now)", re.IGNORECASE)
_SECTION_SPLIT_RE = re.compile(r"[\r\n]+|(?<=[.!?;])\s+")
_REQUIRED_SECTION_RE = re.compile(r"\b(?:required|must[- ]have|minimum qualifications|qualifications|requirements|essential skills|what you(?:'|’)ll need)\b", re.IGNORECASE)
_PREFERRED_SECTION_RE = re.compile(r"\b(?:preferred|nice[- ]to[- ]have|desired|bonus|a plus|advantageous)\b", re.IGNORECASE)
_ACTION_VERB_RE = re.compile(
    r"\b(?:built|created|designed|developed|implemented|improved|integrated|led|maintained|managed|"
    r"migrated|optimized|automated|analyzed|analysed|deployed|delivered|engineered|launched|reduced|"
    r"resolved|secured|streamlined|trained|configured|architected|increased|supported|established)\b",
    re.IGNORECASE,
)


class TextPreprocessor:
    """Turns raw resume and job text into normalised text, skills and experience values."""

    def extract_text_from_pdf(self, file_bytes: bytes) -> str:
        with fitz.open(stream=file_bytes, filetype="pdf") as document:
            pages = [page.get_text("text") for page in document]
        return "\n".join(pages).strip()

    def clean_text(self, text: str) -> str:
        if not text:
            return ""
        lowered = text.lower()
        lowered = _URL_RE.sub(" ", lowered)
        lowered = _EMAIL_RE.sub(" ", lowered)
        lowered = lowered.replace("c++", " cpp ").replace("c#", " csharp ").replace(".net", " dotnet ")
        tokens = [token.strip("./+#") for token in _TOKEN_RE.findall(lowered)]
        tokens = [token for token in tokens if token and token not in _STOPWORDS]
        return " ".join(self._lemmatize(token) for token in tokens)

    def extract_skills(self, text: str) -> list[str]:
        padded = f" {self.clean_text(text)} "
        found: set[str] = set()
        for skill in _CANONICAL_SKILLS:
            for alias in SKILL_TAXONOMY[skill]:
                alias_norm = self.clean_text(alias)
                if alias_norm and re.search(rf"(?<![a-z0-9]){re.escape(alias_norm)}(?![a-z0-9])", padded):
                    found.add(skill)
                    break
        return sorted(found)

    def extract_job_skill_groups(self, text: str) -> tuple[list[str], list[str]]:
        required: set[str] = set()
        preferred: set[str] = set()
        section = "required"
        for chunk in _SECTION_SPLIT_RE.split(text or ""):
            if _PREFERRED_SECTION_RE.search(chunk):
                section = "preferred"
            elif _REQUIRED_SECTION_RE.search(chunk):
                section = "required"
            skills = set(self.extract_skills(chunk))
            (preferred if section == "preferred" else required).update(skills)

        all_skills = set(self.extract_skills(text or ""))
        preferred &= all_skills
        required |= all_skills - preferred
        return sorted(required), sorted(preferred)

    def extract_evidence_skills(self, text: str) -> list[str]:
        evidence: set[str] = set()
        for chunk in _SECTION_SPLIT_RE.split(text or ""):
            if _ACTION_VERB_RE.search(chunk):
                evidence.update(self.extract_skills(chunk))
        return sorted(evidence)

    def extract_experience_years(self, text: str) -> float:
        stated = [float(match) for match in _YEARS_RE.findall(text or "")]
        if stated:
            return max(stated)

        current_year = date.today().year
        ranges = []
        for start, end in _RANGE_RE.findall(text or ""):
            start_year = int(start)
            end_year = current_year if end.lower() in {"present", "current", "now"} else min(int(end), current_year)
            if end_year > start_year:
                ranges.append((start_year, end_year))

        merged_ranges = []
        for start_year, end_year in sorted(ranges):
            if merged_ranges and start_year <= merged_ranges[-1][1]:
                previous_start, previous_end = merged_ranges[-1]
                merged_ranges[-1] = (previous_start, max(previous_end, end_year))
            else:
                merged_ranges.append((start_year, end_year))

        total = sum(end_year - start_year for start_year, end_year in merged_ranges)
        return round(min(total, 40.0), 1)

    @staticmethod
    def _lemmatize(token: str) -> str:
        """Light suffix normalisation; avoids the WordNet download that fails offline."""
        if len(token) > 4 and token.endswith("ies"):
            return token[:-3] + "y"
        if len(token) > 4 and token.endswith("ing"):
            return token[:-3]
        if len(token) > 3 and token.endswith("ed"):
            return token[:-2]
        if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
            return token[:-1]
        return token

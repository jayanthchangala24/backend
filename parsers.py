import re
import io
import json
import math
from difflib import SequenceMatcher
from PyPDF2 import PdfReader
from docx import Document
try:
    from app.models import JDStructure, ParsedResume, Requirement, ResumeSection
    from app.skills_extractor import extract_skills_simple
except ImportError:
    from models import JDStructure, ParsedResume, Requirement, ResumeSection
    from skills_extractor import extract_skills_simple
import google.generativeai as genai
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Set Gemini API key from environment variable
genai.configure(api_key=os.getenv("GEMINI_API_KEY", "your-api-key-here"))

# ✅ SAFE JSON PARSER (MANDATORY)
def safe_json_parse(text):
    if not text:
        return {}
    
    text = text.strip()
    
    if text.startswith("```"):
        text = text.replace("```json", "").replace("```", "").strip()
    
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        try:
            start = text.find("{")
            end = text.rfind("}") + 1
            if start != -1 and end != -1:
                return json.loads(text[start:end])
        except Exception:
            pass
    
    return {}  # ✅ NEVER CRASH

# ---------- Skill extraction helpers (regex + Gemini fusion) ----------

def _normalize_skill_name(skill: str) -> str:
    if not isinstance(skill, str):
        return ""
    s = skill.strip()
    # Basic normalization rules while keeping brand capitalization readable later
    replacements = {
        "javascript": "JavaScript",
        "typescript": "TypeScript",
        "nodejs": "Node.js",
        "node": "Node.js",
        "reactjs": "React",
        "react.js": "React",
        "aws": "AWS",
        "azure": "Azure",
        "gcp": "GCP",
        "ci/cd": "CI/CD",
        "devops": "DevOps",
        "sre": "SRE",
        "k8s": "Kubernetes",
        "ml": "Machine Learning",
        "ai": "AI",
        "ms sql": "SQL Server",
        "sql server": "SQL Server",
        "postgres": "PostgreSQL",
        "ad": "Active Directory",
    }
    low = s.lower()
    if low in replacements:
        return replacements[low]
    # Title-case words with reasonable heuristics
    if low in {"c", "c++", "c#"}:
        return skill.upper()
    if low in {".net", "dotnet"}:
        return ".NET"
    if low in {"sap", "etl", "erp", "qa", "sdet", "ba", "ui", "ux"}:
        return low.upper()
    # Preserve inner case for known branded tools
    return s[:1].upper() + s[1:]


def _dedupe_skills(skills):
    seen = set()
    out = []
    for s in skills or []:
        if not s:
            continue
        norm_key = _normalize_skill_name(s).lower()
        if norm_key not in seen:
            seen.add(norm_key)
            out.append(_normalize_skill_name(s))
    return out


def _extract_skills_gemini_array(text: str, domain_hint: str = ""):
    """Lightweight helper to ask Gemini for a JSON array of skills."""
    api_key = os.getenv("GEMINI_API_KEY", "your-api-key-here")
    if api_key == "your-api-key-here":
        return []
    try:
        model = genai.GenerativeModel('gemini-1.5-pro')
        prompt = f"""
        You are assisting a US IT recruiter. Extract a comprehensive, deduplicated list of skills from the text below.
        Include programming languages, frameworks, cloud/platforms, DevOps, data/BI, ERP/CRM, cybersecurity, testing/QA,
        and common US IT roles/skills (e.g., .NET, C#, Java, Python, React, Angular, Node.js, AWS, Azure, GCP, Kubernetes,
        Docker, Terraform, Jenkins, CI/CD, Kafka, Hadoop, Spark, Snowflake, Databricks, SQL Server, Oracle, MySQL,
        PostgreSQL, MongoDB, Power BI, Tableau, SSIS, SSRS, SAP (modules), ServiceNow, Workday, Salesforce, Dynamics 365,
        Active Directory, M365, Windows Server, Linux, SDET, Selenium, Cypress, JMeter, API Testing, Business Analyst.
        
        If context hint is provided, bias towards that domain: {domain_hint}
        
        Return ONLY a JSON array of unique skill names, e.g.:
        [".NET", "C#", "Azure", "Azure DevOps", "Kubernetes", "SQL Server", "Power BI"]
        
        Text:
        {text}
        """
        resp = model.generate_content(prompt, generation_config=genai.types.GenerationConfig(
            temperature=0.1,
            max_output_tokens=300,
        ))
        resp_text = resp.text.strip()
        m = re.search(r"\[.*\]", resp_text, re.DOTALL)
        if not m:
            return []
        arr = safe_json_parse(m.group())
        return arr if isinstance(arr, list) else []
    except Exception as e:
        print(f"Gemini generic skills extraction error: {e}")
        return []

def extract_text_from_file(file_bytes: bytes, filename: str) -> str:
    """Extract text from PDF or DOCX file."""
    if filename.lower().endswith('.pdf'):
        reader = PdfReader(io.BytesIO(file_bytes))
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
        return text
    elif filename.lower().endswith('.docx'):
        doc = Document(io.BytesIO(file_bytes))
        text = ""
        for para in doc.paragraphs:
            text += para.text + "\n"
        return text
    else:
        # Assume plain text
        return file_bytes.decode('utf-8', errors='ignore')

def _calculate_title_similarity(title1: str, title2: str) -> float:
    """Calculate similarity between two job titles using multiple methods."""
    if not title1 or not title2:
        return 0.0
    
    # Normalize titles
    t1 = title1.lower().strip()
    t2 = title2.lower().strip()
    
    # Exact match
    if t1 == t2:
        return 1.0
    
    # Check if one contains the other
    if t1 in t2 or t2 in t1:
        return 0.85
    
    # Use SequenceMatcher for similarity
    base_similarity = SequenceMatcher(None, t1, t2).ratio()
    
    # Extract key words and check
    key_words1 = set(t1.replace('-', ' ').replace('/', ' ').split())
    key_words2 = set(t2.replace('-', ' ').replace('/', ' ').split())
    
    # Remove common words
    common_words = {'engineer', 'developer', 'analyst', 'manager', 'specialist', 'architect', 
                    'senior', 'junior', 'lead', 'principal', 'staff', 'director', 'chief'}
    key_words1 = key_words1 - common_words
    key_words2 = key_words2 - common_words
    
    # Calculate word overlap
    if key_words1 and key_words2:
        overlap = len(key_words1 & key_words2)
        total = len(key_words1 | key_words2)
        word_similarity = overlap / total if total > 0 else 0
        
        # Combine scores (word overlap is more important for job titles)
        combined_score = (base_similarity * 0.4) + (word_similarity * 0.6)
        return round(combined_score, 2)
    
    return round(base_similarity, 2)


def extract_job_title_and_location_from_beginning(job_description: str):
    """Extract job title and location from the beginning of the job description using only Gemini AI."""
    # Get the first 1000 characters for analysis (most job titles and locations are in the beginning)
    beginning = job_description[:1000]
    
    # Initialize variables
    job_title = None
    work_location = None
    
    # Use Gemini AI for extraction
    api_key = os.getenv("GEMINI_API_KEY", "your-api-key-here")
    if api_key == "your-api-key-here":
        # Mock response for development
        return "Software Engineer", "New York, NY"
    
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-1.5-pro')
        
        # Focus on extracting only from the beginning
        prompt = f"""
        Extract ONLY the job title and work location from the BEGINNING of this job description.
        
        Look for these elements in the first paragraph or at the start of the document:
        - Job title (often appears as "Job Title:", "Position:", "Role:", or at the top)
        - Work location (often appears as "Location:", "Work Location:", "Based in:", or similar)
        
        Return your answer as a simple JSON object:
        {{
            "job_title": "Senior Software Engineer",
            "work_location": "San Francisco, CA"
        }}
        
        IMPORTANT: Only use information from the beginning of the document.
        If information is not clearly stated in the beginning, return "Not Specified" for that field.
        
        Job Description (first 1000 characters):
        {beginning}
        """
        
        response = model.generate_content(prompt, generation_config=genai.types.GenerationConfig(
            temperature=0.1,
            max_output_tokens=150,
        ))
        
        # Clean the response text to extract JSON
        response_text = response.text.strip()
        print(f"Gemini beginning extraction response: {response_text}")
        
        # Try to extract JSON from the response
        json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
        if json_match:
            result = json.loads(json_match.group())
            job_title = result.get('job_title')
            work_location = result.get('work_location')
    
    except Exception as e:
        print(f"Gemini beginning extraction error: {e}")
    
    # Return default values if nothing was found
    if not job_title:
        job_title = "Not Specified"
    if not work_location:
        work_location = "Not Specified"
    
    return job_title, work_location

def parse_jd(job_description: str) -> JDStructure:
    """Parse JD into structured requirements using Gemini AI."""
    jd_lower = job_description.lower()

    # Extract job title and location using Gemini AI with full JD
    job_title = extract_job_title_gemini_force(job_description)
    work_location = extract_location_gemini_force(job_description)
    
    # Check for government experience requirement
    requires_government_experience = any(keyword in jd_lower for keyword in [
        'government', 'federal', 'state', 'public sector', 'govt', 'gov', 
        'us government', 'federal government', 'government experience',
        'public trust', 'security clearance', 'clearance required',
        'federal agency', 'government contract', 'government client'
    ])
    
    # Extract skills using taxonomy-based extraction (NEW)
    try:
        jd_skills = extract_skills_simple(job_description)
    except Exception as e:
        print(f"Skills extractor error for JD: {e}, falling back to regex")
        jd_skills = []
    
    # Also use regex patterns as fallback/enhancement
    skill_patterns = {
        "Python": ["python", "py", "django", "flask", "pandas", "numpy"],
        "Java": ["java", "spring", "j2ee", "jsp", "servlet"],
        "JavaScript": ["javascript", "js", "ecmascript", "typescript", "ts"],
        "AWS": ["aws", "amazon web services", "s3", "ec2", "lambda", "cloudformation"],
        "Azure": ["azure", "microsoft azure"],
        "GCP": ["gcp", "google cloud", "google cloud platform"],
        "SQL": ["sql", "mysql", "postgresql", "oracle", "sql server", "database"],
        "React": ["react", "reactjs", "react.js"],
        "Node.js": ["node", "nodejs", "node.js", "express"],
        "Docker": ["docker", "container", "containers"],
        "Kubernetes": ["kubernetes", "k8s", "kube"],
        "Git": ["git", "github", "gitlab", "version control"],
        "CI/CD": ["ci/cd", "jenkins", "gitlab ci", "github actions", "azure devops"],
        "Agile": ["agile", "scrum", "sprint", "kanban"],
        "DevOps": ["devops", "sre", "site reliability"],
        "Linux": ["linux", "unix", "bash", "shell scripting"],
        "Microservices": ["microservices", "microservice", "api", "rest", "graphql"],
        "Machine Learning": ["machine learning", "ml", "tensorflow", "pytorch", "ai"],
        "Data Science": ["data science", "data analysis", "pandas", "numpy"],
        "Security": ["security", "cybersecurity", "nist", "fedramp", "hipaa", "soc2"],
        "Testing": ["testing", "test", "qa", "selenium", "junit", "pytest"]
    }
    
    core_skills = []
    preferred_skills = []
    nice_skills = []
    mandatory_requirements = []
    
    # Check for mandatory requirements
    if "clearance" in jd_lower or "public trust" in jd_lower or "security clearance" in jd_lower:
        mandatory_requirements.append("Security clearance (Public Trust or higher)")
    if re.search(r'\d+\+?\s*years?\s*(of\s*)?experience', jd_lower):
        match = re.search(r'(\d+)\+?\s*years?\s*(of\s*)?experience', jd_lower)
        mandatory_requirements.append(f"{match.group(1)}+ years of experience")
    if "bachelor" in jd_lower or "degree" in jd_lower:
        mandatory_requirements.append("Bachelor's degree or equivalent")
    
    # Extract skills based on patterns
    for skill_name, patterns in skill_patterns.items():
        found = any(pattern in jd_lower for pattern in patterns)
        if found and skill_name not in jd_skills:
            jd_skills.append(skill_name)
            # Determine category based on context and frequency
            count = sum(jd_lower.count(pattern) for pattern in patterns)
            if count >= 2 or skill_name in ["Python", "Java", "JavaScript", "AWS", "SQL"]:
                core_skills.append(skill_name)
            elif count == 1:
                preferred_skills.append(skill_name)
            else:
                nice_skills.append(skill_name)

    # Build requirements list with proper weights
    requirements = []
    weight_model = {
        "Core Technical Skills": 0.35,
        "Hands-on Experience": 0.20,
        "Gov/Compliance Fit": 0.15,
        "SDLC/Documentation": 0.08,
        "Soft Skills": 0.07,
        "Mandatory Conditions": 0.10,
        "Recency Bonus": 0.05
    }
    
    # Calculate weights based on category
    total_reqs = len(mandatory_requirements) + len(core_skills) + len(preferred_skills) + len(nice_skills)
    if total_reqs == 0:
        total_reqs = 1  # Avoid division by zero
    
    # Mandatory requirements (weight: 0.15 each, max 0.30 total)
    for req in mandatory_requirements:
        requirements.append(Requirement(
            category="MANDATORY",
            description=req,
            weight=0.15 / max(len(mandatory_requirements), 1)
        ))
    
    # Core skills (weight: 0.35 / len(core_skills))
    core_weight = 0.35 / max(len(core_skills), 1) if core_skills else 0
    for skill in core_skills:
        requirements.append(Requirement(
            category="CORE",
            description=skill,
            weight=core_weight
        ))
    
    # Preferred skills (weight: 0.20 / len(preferred_skills))
    pref_weight = 0.20 / max(len(preferred_skills), 1) if preferred_skills else 0
    for skill in preferred_skills:
        requirements.append(Requirement(
            category="PREFERRED",
            description=skill,
            weight=pref_weight
        ))
    
    # Nice to have skills (weight: 0.10 / len(nice_skills))
    nice_weight = 0.10 / max(len(nice_skills), 1) if nice_skills else 0
    for skill in nice_skills:
        requirements.append(Requirement(
            category="NICE TO HAVE",
            description=skill,
            weight=nice_weight
        ))

    return JDStructure(
        requirements=requirements, 
        weight_model=weight_model,
        job_title=job_title,
        work_location=work_location,
        requires_government_experience=requires_government_experience,
        jd_skills=jd_skills
    )

def extract_resume(resume_text):
    """Extract structured resume data using Gemini AI."""
    prompt = f"""
You are an ATS-grade Resume Analysis AI.
 
Extract ONLY the following fields from the resume text.
If information is missing, return null.
 
Return valid JSON only.
 
Fields:
- skills: list of technical and functional skills
- total_experience_years: number
- roles: list of job titles
- domains: list of domains (IT, Healthcare, Finance, GovTech, etc.)
 
Resume Text:
{resume_text}
"""
    
    api_key = os.getenv("GEMINI_API_KEY", "your-api-key-here")
    if api_key == "your-api-key-here":
        # Mock response for development
        return {
            "skills": ["Python", "JavaScript", "AWS", "Docker"],
            "total_experience_years": 5,
            "roles": ["Software Engineer", "DevOps Engineer"],
            "domains": ["IT", "Cloud Computing"]
        }
    else:
        try:
            model = genai.GenerativeModel('gemini-1.5-pro')
            response = model.generate_content(prompt, generation_config=genai.types.GenerationConfig(
                temperature=0
            ))
            return safe_json_parse(response.text)
        except Exception as e:
            print(f"Gemini resume extraction error: {e}")
            return {
                "skills": [],
                "total_experience_years": None,
                "roles": [],
                "domains": []
            }

def extract_jd_insights(jd_text):
    """Extract structured JD insights using Gemini AI."""
    prompt = f"""
You are an enterprise JD parser.
 
Extract ONLY the following fields.
Return valid JSON only.
 
Fields:
- mandatory_skills
- preferred_skills
- min_experience_years
- role
- domain
 
Job Description:
{jd_text}
"""
    
    api_key = os.getenv("GEMINI_API_KEY", "your-api-key-here")
    if api_key == "your-api-key-here":
        # Mock response for development
        return {
            "mandatory_skills": ["Python", "AWS"],
            "preferred_skills": ["Kubernetes", "Terraform"],
            "min_experience_years": 3,
            "role": "Cloud Engineer",
            "domain": "IT"
        }
    else:
        try:
            model = genai.GenerativeModel('gemini-1.5-pro')
            response = model.generate_content(prompt, generation_config=genai.types.GenerationConfig(
                temperature=0
            ))
            return safe_json_parse(response.text)
        except Exception as e:
            print(f"Gemini JD extraction error: {e}")
            return {
                "mandatory_skills": [],
                "preferred_skills": [],
                "min_experience_years": None,
                "role": None,
                "domain": None
            }

def calculate_experience_from_dates(resume_text: str) -> int:
    """Calculate years of experience from work timeline dates in resume."""
    import datetime

    # Common date patterns in resumes
    date_patterns = [
        # MM/YYYY or MM-YYYY or MM.YYYY
        r'(\d{1,2})[/-](\d{4})',
        # Month YYYY (e.g., "January 2020")
        r'(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{4})',
        # YYYY only
        r'\b(19|20)\d{2}\b',
        # Present, Current, Now
        r'\b(?:present|current|now|today)\b'
    ]

    # Month name to number mapping
    month_map = {
        'january': 1, 'february': 2, 'march': 3, 'april': 4, 'may': 5, 'june': 6,
        'july': 7, 'august': 8, 'september': 9, 'october': 10, 'november': 11, 'december': 12,
        'jan': 1, 'feb': 2, 'mar': 3, 'apr': 4, 'jun': 6, 'jul': 7, 'aug': 8, 'sep': 9, 'oct': 10, 'nov': 11, 'dec': 12
    }

    dates_found = []
    current_year = datetime.datetime.now().year

    # Extract all dates from the resume
    for pattern in date_patterns:
        matches = re.findall(pattern, resume_text, re.IGNORECASE)
        for match in matches:
            try:
                if len(match) == 2:  # MM/YYYY format
                    month, year = match
                    month = int(month)
                    year = int(year)
                    if 1 <= month <= 12 and 1950 <= year <= current_year + 1:
                        dates_found.append((year, month))
                elif len(match) == 1:  # YYYY or Month YYYY
                    if match[0].isdigit():  # YYYY
                        year = int(match[0])
                        if 1950 <= year <= current_year + 1:
                            dates_found.append((year, 1))  # Default to January
                    else:  # Month YYYY
                        month_name = match[0].lower()
                        if month_name in month_map:
                            # Look for the year in nearby text
                            year_match = re.search(r'\b(19|20)\d{2}\b', resume_text[resume_text.lower().find(month_name):resume_text.lower().find(month_name)+20])
                            if year_match:
                                year = int(year_match.group())
                                if 1950 <= year <= current_year + 1:
                                    dates_found.append((year, month_map[month_name]))
            except (ValueError, IndexError):
                continue

    # Handle "Present" or "Current"
    if re.search(r'\b(?:present|current|now|today)\b', resume_text, re.IGNORECASE):
        dates_found.append((current_year, datetime.datetime.now().month))

    # Remove duplicates and sort
    dates_found = list(set(dates_found))
    dates_found.sort()

    if len(dates_found) < 2:
        return None  # Not enough dates to calculate experience

    # Calculate total experience by finding the earliest and latest dates
    # and accounting for potential gaps
    earliest_date = min(dates_found)
    latest_date = max(dates_found)

    # Convert to datetime objects for calculation
    earliest = datetime.datetime(earliest_date[0], earliest_date[1], 1)
    latest = datetime.datetime(latest_date[0], latest_date[1], 1)

    # Calculate total months of experience
    total_months = (latest.year - earliest.year) * 12 + (latest.month - earliest.month)

    # Convert to years (round to nearest 0.5)
    years_experience = round(total_months / 12 * 2) / 2

    # Sanity check: reasonable range
    if 0 < years_experience <= 50:
        return int(years_experience) if years_experience == int(years_experience) else years_experience
    else:
        return None


def parse_resume(resume_text: str, linkedin: str = None, github: str = None, certs: list = None) -> ParsedResume:
    """Parse resume and optional sources using Gemini AI."""
    # Combine sources
    full_text = resume_text
    if linkedin:
        full_text += "\n\nLINKEDIN PROFILE:\n" + linkedin
    if github:
        full_text += "\n\nGITHUB PROFILE:\n" + github
    
    # Extract structured data using Gemini AI
    gemini_data = extract_resume(full_text)
    
    # Extract skills using taxonomy-based extraction (NEW)
    full_text_lower = full_text.lower()
    
    # Use the new skills_extractor module for accurate skill extraction
    try:
        skills = extract_skills_simple(full_text)
    except Exception as e:
        print(f"Skills extractor error: {e}, falling back to regex")
        skills = []
        
    # Also extract skills using regex as fallback/enhancement
    skill_patterns = {
        "Python": ["python", "py", "django", "flask", "pandas", "numpy", "scikit"],
        "Java": ["java", "spring", "j2ee", "jsp", "servlet", "junit"],
        "JavaScript": ["javascript", "js", "ecmascript", "typescript", "ts", "node.js", "nodejs"],
        "TypeScript": ["typescript", "ts"],
        "AWS": ["aws", "amazon web services", "s3", "ec2", "lambda", "cloudformation", "rds"],
        "Azure": ["azure", "microsoft azure"],
        "GCP": ["gcp", "google cloud", "google cloud platform"],
        "SQL": ["sql", "mysql", "postgresql", "oracle", "sql server", "database", "mongodb", "nosql"],
        "React": ["react", "reactjs", "react.js"],
        "Node.js": ["node", "nodejs", "node.js", "express"],
        "Docker": ["docker", "container", "containers"],
        "Kubernetes": ["kubernetes", "k8s", "kube"],
        "Git": ["git", "github", "gitlab", "version control"],
        "CI/CD": ["ci/cd", "jenkins", "gitlab ci", "github actions", "azure devops", "circleci"],
        "Agile": ["agile", "scrum", "sprint", "kanban"],
        "DevOps": ["devops", "sre", "site reliability"],
        "Linux": ["linux", "unix", "bash", "shell scripting"],
        "Microservices": ["microservices", "microservice", "api", "rest", "graphql"],
        "Machine Learning": ["machine learning", "ml", "tensorflow", "pytorch", "ai"],
        "Data Science": ["data science", "data analysis", "pandas", "numpy"],
        "Security": ["security", "cybersecurity", "nist", "fedramp", "hipaa", "soc2"],
        "Testing": ["testing", "test", "qa", "selenium", "junit", "pytest"]
    }

    for skill_name, patterns in skill_patterns.items():
        if any(pattern in full_text_lower for pattern in patterns):
            if skill_name not in skills:
                skills.append(skill_name)
    
    # Extract tools from skills (tools are typically DevOps/infra skills)
    tool_keywords = ["Git", "Docker", "Kubernetes", "Jenkins", "CI/CD", "Linux", "Bash", "Shell", 
                     "Terraform", "Ansible", "Maven", "Gradle", "NPM", "Yarn", "Helm", "Vault",
                     "Prometheus", "Grafana", "ELK", "Splunk", "Nagios", "Zabbix"]
    tools = [skill for skill in skills if any(tool.lower() in skill.lower() for tool in tool_keywords)]

    # Try Gemini AI enhancement if API key is available
    api_key = os.getenv("GEMINI_API_KEY", "your-api-key-here")
    if api_key != "your-api-key-here" and len(skills) < 3:  # Only try AI if regex found few skills
        try:
            import google.generativeai as genai
            genai.configure(api_key=api_key)
            model = genai.GenerativeModel('gemini-1.5-pro')

            skills_prompt = f"""
            Extract all technical skills mentioned in this resume. Include:
            - Programming languages (Python, Java, JavaScript, etc.)
            - Frameworks and libraries (React, Django, Spring, etc.)
            - Tools and platforms (Docker, Kubernetes, AWS, etc.)
            - Databases (SQL, MongoDB, PostgreSQL, etc.)
            - Methodologies (Agile, DevOps, CI/CD, etc.)

            Return your answer as a simple JSON array of skill names:
            ["Python", "Django", "AWS", "Docker", "PostgreSQL", "Agile"]

            Only include skills that are clearly mentioned or demonstrated in the resume.

            Resume:
            {full_text}
            """

            response = model.generate_content(skills_prompt, generation_config=genai.types.GenerationConfig(
                temperature=0.1,
                max_output_tokens=300,
            ))

            # Clean the response text to extract JSON array
            response_text = response.text.strip()
            print(f"Gemini skills response: {response_text}")

            import json

            # Look for JSON array in the response
            json_match = re.search(r'\[.*\]', response_text, re.DOTALL)
            if json_match:
                extracted_skills = json.loads(json_match.group())
                if isinstance(extracted_skills, list) and len(extracted_skills) > len(skills):
                    # Use AI results if they found more skills
                    skills = extracted_skills
                    tool_keywords = ["Git", "Docker", "Kubernetes", "CI/CD", "Linux", "Jenkins", "GitLab CI", "GitHub Actions", "Bash", "Shell"]
                    tools = [skill for skill in skills if any(tool.lower() in skill.lower() for tool in tool_keywords)]

        except Exception as e:
            print(f"Gemini skills extraction error: {e}")
            # Keep the regex results
            pass
    
    # Extract projects (look for project sections or bullet points with project keywords)
    projects = []
    project_keywords = ["project", "developed", "built", "created", "implemented", "designed"]
    lines = resume_text.split('\n')
    current_project = ""
    in_project_section = False
    
    for i, line in enumerate(lines):
        line_lower = line.lower().strip()
        # Check if this is a project section header
        if any(keyword in line_lower for keyword in ["projects", "project experience", "portfolio"]):
            in_project_section = True
            continue
        # Check if we've moved to a new section
        if line_lower and not line_lower.startswith(('•', '-', '*', '·')) and len(line) < 50:
            if any(keyword in line_lower for keyword in ["experience", "education", "skills", "certification"]):
                in_project_section = False
                continue
        # Extract project descriptions
        if in_project_section or any(keyword in line_lower for keyword in project_keywords):
            if line.strip() and len(line.strip()) > 20:
                projects.append(line.strip()[:200])  # Limit length
    
    # Extract responsibilities (look for experience sections)
    responsibilities = []
    resp_keywords = ["responsible", "duties", "responsibilities", "managed", "led", "oversaw"]
    in_experience = False
    
    for line in lines:
        line_lower = line.lower().strip()
        if any(keyword in line_lower for keyword in ["experience", "employment", "work history"]):
            in_experience = True
            continue
        if line_lower and not line_lower.startswith(('•', '-', '*', '·')) and len(line) < 50:
            if any(keyword in line_lower for keyword in ["education", "projects", "skills"]):
                in_experience = False
                continue
        if in_experience and any(keyword in line_lower for keyword in resp_keywords):
            if line.strip() and len(line.strip()) > 15:
                responsibilities.append(line.strip()[:200])
        elif in_experience and line.strip().startswith(('•', '-', '*', '·')):
            if len(line.strip()) > 15:
                responsibilities.append(line.strip()[1:].strip()[:200])
    
    # Extract achievements (look for achievement keywords and metrics)
    achievements = []
    achievement_keywords = ["achieved", "increased", "decreased", "improved", "reduced", "delivered", "awarded"]
    metrics_pattern = re.compile(r'\d+%|\$\d+|\d+\s*(million|thousand|k|m)')
    
    for line in lines:
        line_lower = line.lower()
        if any(keyword in line_lower for keyword in achievement_keywords) or metrics_pattern.search(line):
            if line.strip() and len(line.strip()) > 15:
                achievements.append(line.strip()[:200])
    
    # Extract timeline information
    timeline = "Timeline available" if any(keyword in full_text_lower for keyword in ["experience", "employment", "years", "months"]) else "Limited timeline info"
    date_pattern = re.compile(r'\d{4}|\d{1,2}/\d{4}|\d{1,2}-\d{4}')
    if date_pattern.search(resume_text):
        timeline = "Timeline with dates found"
    
    # Assess communication quality
    word_count = len(resume_text.split())
    has_proper_structure = any(keyword in full_text_lower for keyword in ["experience", "education", "skills"])
    communication_quality = "Clear and professional" if word_count > 200 and has_proper_structure else ("Professional" if word_count > 100 else "Basic")
    
    # Extract certifications
    certifications = certs or []
    cert_keywords = ["certified", "certification", "certificate", "aws certified", "microsoft certified"]
    for line in lines:
        line_lower = line.lower()
        if any(keyword in line_lower for keyword in cert_keywords):
            # Extract certification name
            cert_match = re.search(r'([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)', line)
            if cert_match and cert_match.group(1) not in ["Certified", "Certification"]:
                cert_name = cert_match.group(1)
                if cert_name not in certifications:
                    certifications.append(cert_name)
    
    # Extract location
    location = None
    location_patterns = [
        r'(?:location|address|based\s*in|residing\s*in)[\s:]+([A-Z][A-Za-z\s,]+?)(?:\n|\.|,|$)',
        r'([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)?),\s*(?:CA|NY|TX|FL|VA|MD|DC|IL|WA|MA|GA|NC|NJ|PA|OH|MI|AZ|CO|TN|IN|MO|WI|MN|SC|AL|LA|KY|OR|OK|CT|IA|AR|UT|NV|MS|KS|NM|NE|WV|ID|HI|RI|NH|ME|MT|DE|SD|ND|AK|VT|WY|DC)',
        r'(?:Washington\s*DC|New\s*York|California|Texas|Florida|Virginia|Maryland|New\s*Jersey|Illinois|Massachusetts)'
    ]
    for pattern in location_patterns:
        match = re.search(pattern, resume_text, re.IGNORECASE)
        if match:
            location = match.group(1).strip() if match.groups() else match.group(0).strip()
            break
    
    # Extract years of experience - check direct mentions first, then calculate from dates
    years_experience = None

    # First, check for direct experience mentions
    exp_patterns = [
        r'(\d+)\+?\s*years?\s*(?:of\s*)?(?:experience|exp)',
        r'(\d+)\+?\s*yrs?\s*(?:of\s*)?(?:experience|exp)',
        r'experience[:\s]+(\d+)\+?\s*years?',
        r'total\s*(?:of\s*)?(\d+)\+?\s*years?\s*(?:of\s*)?(?:experience|exp)',
        r'over\s*(\d+)\s*years?\s*(?:of\s*)?(?:experience|exp)',
        r'(\d+)\s*years?\s*professional\s*experience'
    ]
    for pattern in exp_patterns:
        match = re.search(pattern, full_text_lower)
        if match:
            years_experience = int(match.group(1))
            break

    # If no direct mention found, try to calculate from work timeline dates
    if years_experience is None:
        years_experience = calculate_experience_from_dates(full_text)
    
    # Check for government experience
    government_experience = any(keyword in full_text_lower for keyword in [
        'government', 'federal', 'state', 'public sector', 'govt', 'gov',
        'us government', 'federal government', 'government contract',
        'federal agency', 'government client', 'public trust',
        'security clearance', 'clearance', 'federal employee',
        'department of', 'usda', 'dhs', 'dod', 'va', 'hhs', 'doe', 'doj',
        'irs', 'ssa', 'gsa', 'nsa', 'cia', 'fbi', 'federal contractor'
    ])
    
    sections = ResumeSection(
        skills=skills,
        tools=tools,
        projects=projects[:10] if projects else [],  # Limit to 10 projects
        responsibilities=responsibilities[:15] if responsibilities else [],  # Limit to 15
        achievements=achievements[:10] if achievements else [],  # Limit to 10
        timeline=timeline,
        certifications=certifications,
        communication_quality=communication_quality,
        location=location,
        government_experience=government_experience,
        years_experience=years_experience
    )

    inconsistencies = []  # Detect if needed

    return ParsedResume(sections=sections, inconsistencies=inconsistencies)


def extract_job_title_enhanced(job_description: str) -> str:
    """Extract job title using enhanced Gemini AI with better accuracy."""
    prompt = f"""
You are a professional job title extraction AI. Analyze the following job description and extract the exact job title.

Rules:
1. Return ONLY the job title as plain text
2. If multiple titles appear, choose the most specific one
3. Remove any prefixes like "Job Title:" or "Position:"
4. Capitalize properly (e.g., "Software Engineer", not "software engineer")
5. If no clear title, return "Not Specified"

Job Description:
{job_description}

Extracted Job Title:
"""
    
    api_key = os.getenv("GEMINI_API_KEY", "your-api-key-here")
    if api_key == "your-api-key-here":
        # Enhanced mock response for development
        import re
        title_patterns = [
            r'(?:job\s*title|position|role|title)[\s:]+([A-Z][A-Za-z\s&]+?)(?:\n|\.|,|$)',
            r'^([A-Z][A-Za-z\s&]{5,50}?)(?:\n|Developer|Engineer|Analyst|Specialist|Manager)',
            r'(?:seeking|looking\s*for|hiring)\s+([A-Z][A-Za-z\s&]+?)(?:\n|\.)'
        ]
        for pattern in title_patterns:
            match = re.search(pattern, job_description, re.IGNORECASE | re.MULTILINE)
            if match:
                return match.group(1).strip()
        return "Software Engineer"
    else:
        try:
            model = genai.GenerativeModel('gemini-1.5-pro')
            response = model.generate_content(prompt, generation_config=genai.types.GenerationConfig(
                temperature=0.1,
                max_output_tokens=50
            ))
            return response.text.strip()
        except Exception as e:
            print(f"Gemini title extraction error: {e}")
            # Fallback to regex
            import re
            title_patterns = [
                r'(?:job\s*title|position|role|title)[\s:]+([A-Z][A-Za-z\s&]+?)(?:\n|\.|,|$)',
                r'^([A-Z][A-Za-z\s&]{5,50}?)(?:\n|Developer|Engineer|Analyst|Specialist|Manager)',
                r'(?:seeking|looking\s*for|hiring)\s+([A-Z][A-Za-z\s&]+?)(?:\n|\.)'
            ]
            for pattern in title_patterns:
                match = re.search(pattern, job_description, re.IGNORECASE | re.MULTILINE)
                if match:
                    return match.group(1).strip()
            return "Not Specified"


def extract_work_location_enhanced(job_description: str) -> str:
    """Extract work location using enhanced Gemini AI with better accuracy."""
    prompt = f"""
You are a professional location extraction AI. Analyze the following job description and extract the work location.

Rules:
1. Return ONLY the location as plain text
2. If remote/hybrid, return "Remote" or "Hybrid"
3. For physical locations, include city and state if available
4. If no clear location, return "Not Specified"
5. Standardize common abbreviations (e.g., "DC" -> "Washington, DC")

Job Description:
{job_description}

Extracted Location:
"""
    
    api_key = os.getenv("GEMINI_API_KEY", "your-api-key-here")
    if api_key == "your-api-key-here":
        # Enhanced mock response for development
        import re
        location_patterns = [
            r'(?:location|work\s*location|based\s*in|office\s*location)[\s:]+([A-Z][A-Za-z\s,]+?)(?:\n|\.|,|$)',
            r'([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)?),\s*(?:CA|NY|TX|FL|VA|MD|DC|IL|WA|MA|GA|NC|NJ|PA|OH|MI|AZ|CO|TN|IN|MO|WI|MN|SC|AL|LA|KY|OR|OK|CT|IA|AR|UT|NV|MS|KS|NM|NE|WV|ID|HI|RI|NH|ME|MT|DE|SD|ND|AK|VT|WY|DC)',
            r'(?:remote|hybrid|onsite|on-site)',
            r'(?:Washington\s*DC|New\s*York|California|Texas|Florida|Virginia|Maryland)'
        ]
        for pattern in location_patterns:
            match = re.search(pattern, job_description, re.IGNORECASE)
            if match:
                location = match.group(1).strip() if match.groups() else match.group(0).strip()
                if 'remote' in location.lower():
                    return "Remote"
                elif 'hybrid' in location.lower():
                    return "Hybrid"
                else:
                    return location
        return "New York, NY"
    else:
        try:
            model = genai.GenerativeModel('gemini-1.5-pro')
            response = model.generate_content(prompt, generation_config=genai.types.GenerationConfig(
                temperature=0.1,
                max_output_tokens=50
            ))
            return response.text.strip()
        except Exception as e:
            print(f"Gemini location extraction error: {e}")
            # Fallback to regex
            import re
            location_patterns = [
                r'(?:location|work\s*location|based\s*in|office\s*location)[\s:]+([A-Z][A-Za-z\s,]+?)(?:\n|\.|,|$)',
                r'([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)?),\s*(?:CA|NY|TX|FL|VA|MD|DC|IL|WA|MA|GA|NC|NJ|PA|OH|MI|AZ|CO|TN|IN|MO|WI|MN|SC|AL|LA|KY|OR|OK|CT|IA|AR|UT|NV|MS|KS|NM|NE|WV|ID|HI|RI|NH|ME|MT|DE|SD|ND|AK|VT|WY|DC)',
                r'(?:remote|hybrid|onsite|on-site)',
                r'(?:Washington\s*DC|New\s*York|California|Texas|Florida|Virginia|Maryland)'
            ]
            for pattern in location_patterns:
                match = re.search(pattern, job_description, re.IGNORECASE)
                if match:
                    location = match.group(1).strip() if match.groups() else match.group(0).strip()
                    if 'remote' in location.lower():
                        return "Remote"
                    elif 'hybrid' in location.lower():
                        return "Hybrid"
                    else:
                        return location
            return "Not Specified"


def extract_job_title_gemini_force(job_description: str) -> str:
    """Force extraction using Gemini AI (bypasses development mock)."""
    prompt = f"""
You are a professional job title extraction AI. Analyze the following job description and extract the EXACT job title.

IMPORTANT: This job description may NOT have keywords like 'Job Title', 'Position', or 'Role'.
You must understand the context and extract the actual role being described.

Rules:
1. Read the entire description to understand the role
2. Look for phrases that describe what the person will be doing
3. Extract the most specific technical title mentioned
4. If technical skills are described (SIEM, Microsoft Sentinel, SOAR, etc.), include them in the title
5. Return a complete, professional job title
6. Never return generic descriptions like "is responsible for..."

Job Description:
{job_description}

Extracted Job Title:
"""
    
    # Force use of Gemini AI - we have the real API key in .env
    try:
        model = genai.GenerativeModel('gemini-1.5-pro')
        response = model.generate_content(prompt, generation_config=genai.types.GenerationConfig(
            temperature=0.2,
            max_output_tokens=60
        ))
        return response.text.strip()
    except Exception as e:
        print(f"Gemini forced title extraction error: {e}")
        # Fallback to context-based extraction
        import re

        # First, try to extract from the beginning of the document (first 500 characters)
        beginning = job_description[:500]
        title_patterns = [
            r'^([A-Z][A-Za-z\s&–-]+?)(?:\n|$)',
            r'(?:job\s*title|position|role)[\s:]+([A-Z][A-Za-z\s&–]+?)(?:\n|\.|,|$)',
            r'^([A-Z][A-Za-z\s&–]+(?:Engineer|Developer|Analyst|Specialist|Architect))(?:\n|$)',
        ]

        for pattern in title_patterns:
            match = re.search(pattern, beginning, re.IGNORECASE | re.MULTILINE)
            if match:
                title = match.group(1).strip()
                if len(title) > 5 and len(title) < 100:  # Reasonable title length
                    return title

        # If no title found at the beginning, look for technical keywords in context
        technical_keywords = [
            r'(SIEM[\s-]*Microsoft[\s-]*Sentinel|Microsoft[\s-]*Sentinel[\s-]*SIEM)',
            r'(SOAR[\s-]*Automation|Automation[\s-]*SOAR)',
            r'(Microsoft[\s-]*Defender|Defender[\s-]*Microsoft)',
            r'(Azure[\s-]*Sentinel|Sentinel[\s-]*Azure)',
            r'(KQL[\s-]*[Dd]eveloper|[Dd]eveloper[\s-]*KQL)',
            r'(Threat[\s-]*Detection|Detection[\s-]*Threat)',
            r'(Incident[\s-]*Response|Response[\s-]*Incident)',
            r'(Cloud[\s-]*Security|Security[\s-]*Cloud)',
            r'(Security[\s-]*Operations|Operations[\s-]*Security)'
        ]

        found_technical = []
        for keyword in technical_keywords:
            matches = re.findall(keyword, job_description, re.IGNORECASE)
            found_technical.extend(matches)

        if found_technical:
            return f"{found_technical[0].strip()} Engineer"

        # Look for responsibility patterns
        responsibility_patterns = [
            r'develop(?:ing|s)?[\s-]*custom[\s-]*automation[\s-]*playbooks',
            r'create(?:s|ing)?[\s-]*detection[\s-]*rules',
            r'implement(?:s|ing)?[\s-]*SOAR[\s-]*solutions',
            r'work(?:s|ing)?[\s-]*with[\s-]*Microsoft[\s-]*Sentinel',
            r'design(?:s|ing)?[\s-]*security[\s-]*solutions',
            r'manage(?:s|ing)?[\s-]*threat[\s-]*detection'
        ]

        for pattern in responsibility_patterns:
            if re.search(pattern, job_description, re.IGNORECASE):
                if 'automation' in pattern:
                    return "SOAR Automation Engineer"
                elif 'detection' in pattern:
                    return "Threat Detection Engineer"
                elif 'Sentinel' in pattern:
                    return "Microsoft Sentinel Engineer"
                elif 'security' in pattern:
                    return "Security Engineer"

        return "Technical Engineer"  # Final fallback


def extract_location_gemini_force(job_description: str) -> str:
    """Force location extraction using Gemini AI (bypasses development mock)."""
    prompt = f"""
You are a precise location extraction AI. Analyze the following job description and extract the EXACT work location.

IMPORTANT: The location may be referenced as "listed above" or similar. You must find the actual location in the text.

Rules:
1. Read the entire description carefully
2. If you see "listed above", "as mentioned", "refer to", etc., look for the actual location elsewhere in the text
3. Return the most specific location found
4. If remote/hybrid, return exactly "Remote" or "Hybrid"
5. For physical locations, include city and state/country
6. If no location found after thorough analysis, return "Not Specified"

Job Description:
{job_description}

Extracted Location:
"""
    
    # Force use of Gemini AI
    try:
        model = genai.GenerativeModel('gemini-1.5-pro')
        response = model.generate_content(prompt, generation_config=genai.types.GenerationConfig(
            temperature=0.1,
            max_output_tokens=50
        ))
        return response.text.strip()
    except Exception as e:
        print(f"Gemini forced location extraction error: {e}")
        # Fallback to comprehensive search
        import re

        # First, try to extract from the beginning of the document (first 500 characters)
        beginning = job_description[:500]

        # Special handling for "listed above" - look for location before it
        if 'listed above' in beginning.lower():
            # Find the position of "listed above"
            listed_pos = beginning.lower().find('listed above')
            # Look in the text before "listed above" for location
            before_listed = beginning[:listed_pos]
            location_patterns = [
                r'([A-Z][a-z]+(?: [A-Z][a-z]+)?,\s*TX)(?:\s*–\s*[A-Z]+)?',  # Specific for TX, capture full
                r'^([A-Z][A-Za-z\s–]+,\s*[A-Z]{2})',  # City, State format
            ]
            for pattern in location_patterns:
                match = re.search(pattern, before_listed, re.IGNORECASE | re.MULTILINE)
                if match:
                    location = match.group(1).strip() if match.groups() else match.group(0).strip()
                    location = re.sub(r'\s+', ' ', location)
                    if len(location) > 3 and len(location) < 50:
                        return location

        location_patterns = [
            r'(?:location|work\s*location|based\s*in|office\s*location|job\s*location)[\s:]+([A-Z][A-Za-z\s,]+?)(?:\n|\.|,|$)',
            r'^[A-Z][A-Za-z\s–]+,\s*[A-Z]{2}(?:\s*–\s*[A-Z]+)?',  # City, State - TYPE format
            r'([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?),\s*(?:TX|CA|NY|FL|VA|MD|DC|IL|WA|MA|GA|NC|NJ|PA|OH|MI|AZ|CO|TN|IN|MO|WI|MN|SC|AL|LA|KY|OR|OK|CT|IA|AR|UT|NV|MS|KS|NM|NE|WV|ID|HI|RI|NH|ME|MT|DE|SD|ND|AK|VT|WY)',
        ]

        for pattern in location_patterns:
            match = re.search(pattern, beginning, re.IGNORECASE | re.MULTILINE)
            if match:
                location = match.group(1).strip() if match.groups() else match.group(0).strip()
                # Clean up the location
                location = re.sub(r'\s+', ' ', location)  # Replace multiple spaces with single space
                if len(location) > 3 and len(location) < 50:  # Reasonable location length
                    return location

        # Search for any location references in full text
        all_text = job_description.lower()

        # Check for remote/hybrid indicators
        if any(word in all_text for word in ['remote', 'work from home', 'telecommute', 'virtual']):
            return "Remote"

        if 'hybrid' in all_text:
            return "Hybrid"

        # Search for city/state patterns in full text
        location_patterns = [
            r'([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?),\s*(?:TX|CA|NY|FL|VA|MD|DC|IL|WA|MA|GA|NC|NJ|PA|OH|MI|AZ|CO|TN|IN|MO|WI|MN|SC|AL|LA|KY|OR|OK|CT|IA|AR|UT|NV|MS|KS|NM|NE|WV|ID|HI|RI|NH|ME|MT|DE|SD|ND|AK|VT|WY)',
            r'(?:Washington\s*DC|New\s*York|California|Texas|Florida|Virginia|Maryland)',
            r'(?:United\s*States|US|USA|U\.S\.|U\.S\.A\.)',
        ]

        for pattern in location_patterns:
            matches = re.findall(pattern, job_description, re.IGNORECASE)
            if matches:
                location = matches[0].strip()
                if len(location) > 3:
                    return location

        return "Not Specified"


def extract_technical_job_title(job_description: str) -> str:
    """Extract specific technical job titles like 'SIEM-Microsoft Sentinel' using Gemini AI."""
    prompt = f"""
You are a specialized technical job title extraction AI. Analyze the following job description and extract the EXACT technical job title.

Rules:
1. Look for specific technical role names like:
   - "SIEM-Microsoft Sentinel"
   - "Microsoft Sentinel Engineer"
   - "SOAR Automation Specialist"
   - "Cloud Security Architect - Azure"
   - "Threat Detection Engineer"
   - "Security Operations Center (SOC) Analyst"

2. If the job involves specific technologies, include them in the title
3. Return the MOST SPECIFIC technical title found
4. If no specific technical title, return the generic job title
5. Always return a title (never empty)

Job Description:
{job_description}

Extracted Technical Job Title:
"""
    
    api_key = os.getenv("GEMINI_API_KEY", "your-api-key-here")
    if api_key == "your-api-key-here":
        # Specialized regex patterns for technical roles
        import re
        technical_patterns = [
            r'(?:SIEM[\s-]*Microsoft[\s-]*Sentinel|Microsoft[\s-]*Sentinel[\s-]*SIEM)',
            r'(?:SOAR[\s-]*Automation[\s-]*Specialist|Automation[\s-]*SOAR[\s-]*Specialist)',
            r'(?:Cloud[\s-]*Security[\s-]*Architect[\s-]*[Aa]zure|Azure[\s-]*Cloud[\s-]*Security[\s-]*Architect)',
            r'(?:Threat[\s-]*Detection[\s-]*Engineer|Detection[\s-]*Threat[\s-]*Engineer)',
            r'(?:Security[\s-]*Operations[\s-]*Center[\s-]*(?:Analyst|Engineer)|SOC[\s-]*(?:Analyst|Engineer))',
            r'(?:Microsoft[\s-]*Defender[\s-]*Specialist|Defender[\s-]*Microsoft[\s-]*Specialist)',
            r'(?:Azure[\s-]*Sentinel[\s-]*Engineer|Sentinel[\s-]*Azure[\s-]*Engineer)',
            r'(?:KQL[\s-]*Developer|Developer[\s-]*KQL)',
            r'(?:Incident[\s-]*Response[\s-]*Specialist|Response[\s-]*Incident[\s-]*Specialist)'
        ]
        
        for pattern in technical_patterns:
            match = re.search(pattern, job_description, re.IGNORECASE)
            if match:
                return match.group(0).strip()
        
        # Fallback to generic title extraction
        return extract_job_title_enhanced(job_description)
    else:
        try:
            model = genai.GenerativeModel('gemini-1.5-pro')
            response = model.generate_content(prompt, generation_config=genai.types.GenerationConfig(
                temperature=0.2,  # Slightly higher for technical roles
                max_output_tokens=60
            ))
            return response.text.strip()
        except Exception as e:
            print(f"Gemini technical title extraction error: {e}")
            # Fallback to regex patterns
            import re
            technical_patterns = [
                r'(?:SIEM[\s-]*Microsoft[\s-]*Sentinel|Microsoft[\s-]*Sentinel[\s-]*SIEM)',
                r'(?:SOAR[\s-]*Automation[\s-]*Specialist|Automation[\s-]*SOAR[\s-]*Specialist)',
                r'(?:Cloud[\s-]*Security[\s-]*Architect[\s-]*[Aa]zure|Azure[\s-]*Cloud[\s-]*Security[\s-]*Architect)',
                r'(?:Threat[\s-]*Detection[\s-]*Engineer|Detection[\s-]*Threat[\s-]*Engineer)',
                r'(?:Security[\s-]*Operations[\s-]*Center[\s-]*(?:Analyst|Engineer)|SOC[\s-]*(?:Analyst|Engineer))',
                r'(?:Microsoft[\s-]*Defender[\s-]*Specialist|Defender[\s-]*Microsoft[\s-]*Specialist)',
                r'(?:Azure[\s-]*Sentinel[\s-]*Engineer|Sentinel[\s-]*Azure[\s-]*Engineer)',
                r'(?:KQL[\s-]*Developer|Developer[\s-]*KQL)',
                r'(?:Incident[\s-]*Response[\s-]*Specialist|Response[\s-]*Incident[\s-]*Specialist)'
            ]
            
            for pattern in technical_patterns:
                match = re.search(pattern, job_description, re.IGNORECASE)
                if match:
                    return match.group(0).strip()
            
            # Final fallback
            return extract_job_title_enhanced(job_description)


def extract_precise_location(job_description: str) -> str:
    """Extract precise location with better handling of 'listed above' references."""
    prompt = f"""
You are a precise location extraction AI. Analyze the following job description and extract the EXACT work location.

Rules:
1. If location says "listed above" or similar, look for the actual location in the text
2. Return the most specific location found
3. If remote/hybrid, return exactly "Remote" or "Hybrid"
4. For physical locations, include city and state/country
5. If no location found, return "Not Specified"

Job Description:
{job_description}

Extracted Precise Location:
"""
    
    api_key = os.getenv("GEMINI_API_KEY", "your-api-key-here")
    if api_key == "your-api-key-here":
        import re
        
        # First try to find actual location references
        location_patterns = [
            r'(?:location|work\s*location|based\s*in|office\s*location|job\s*location)[\s:]+([A-Z][A-Za-z\s,]+?)(?:\n|\.|,|$)',
            r'([A-Z][A-Za-z]+(?:\s+[A-Za-z]+)?),\s*(?:[A-Z]{2}|[A-Za-z\s]+)',  # City, State/Country
            r'(?:remote|hybrid|onsite|on-site|work\s*from\s*home)',
            r'(?:Washington\s*DC|New\s*York|California|Texas|Florida|Virginia|Maryland|United\s*States|US|USA)'
        ]
        
        locations_found = []
        for pattern in location_patterns:
            matches = re.findall(pattern, job_description, re.IGNORECASE)
            locations_found.extend(matches)
        
        # Filter and prioritize
        if locations_found:
            for loc in locations_found:
                if 'remote' in loc.lower():
                    return "Remote"
                elif 'hybrid' in loc.lower():
                    return "Hybrid"
                elif any(city in loc for city in ['Washington', 'New York', 'California', 'Texas']):
                    return loc.strip()
            return locations_found[0].strip()
        
        return "New York, NY"  # Default fallback
    else:
        try:
            model = genai.GenerativeModel('gemini-1.5-pro')
            response = model.generate_content(prompt, generation_config=genai.types.GenerationConfig(
                temperature=0.1,
                max_output_tokens=50
            ))
            return response.text.strip()
        except Exception as e:
            print(f"Gemini precise location extraction error: {e}")
            # Fallback to regex
            import re
            location_patterns = [
                r'(?:location|work\s*location|based\s*in|office\s*location|job\s*location)[\s:]+([A-Z][A-Za-z\s,]+?)(?:\n|\.|,|$)',
                r'([A-Z][A-Za-z]+(?:\s+[A-Za-z]+)?),\s*(?:[A-Z]{2}|[A-Za-z\s]+)',
                r'(?:remote|hybrid|onsite|on-site|work\s*from\s*home)',
                r'(?:Washington\s*DC|New\s*York|California|Texas|Florida|Virginia|Maryland|United\s*States|US|USA)'
            ]
            
            locations_found = []
            for pattern in location_patterns:
                matches = re.findall(pattern, job_description, re.IGNORECASE)
                locations_found.extend(matches)
            
            if locations_found:
                for loc in locations_found:
                    if 'remote' in loc.lower():
                        return "Remote"
                    elif 'hybrid' in loc.lower():
                        return "Hybrid"
                    elif any(city in loc for city in ['Washington', 'New York', 'California', 'Texas']):
                        return loc.strip()
                return locations_found[0].strip()
            
            return "Not Specified"
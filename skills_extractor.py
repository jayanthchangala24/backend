"""
Taxonomy-Based Skills Extraction Module

This module provides a comprehensive skills extraction system that replaces
regex-based matching with a taxonomy-driven approach supporting:
- Exact matching with token boundaries
- Fuzzy matching with similarity scoring
- Context-aware matching using action verbs
- Disambiguation rules for conflicting matches
- Deduplication and confidence scoring
"""

import re
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Set
from enum import Enum
from difflib import SequenceMatcher


# =============================================================================
# DATA STRUCTURES
# =============================================================================

class MatchType(Enum):
    """Type of skill match found."""
    EXACT = "exact"
    FUZZY = "fuzzy"
    CONTEXT = "context"


class SkillCategory(Enum):
    """Categories for skills taxonomy."""
    PROGRAMMING_LANGUAGE = "Programming Language"
    FRAMEWORK = "Framework"
    LIBRARY = "Library"
    TOOL = "Tool"
    PLATFORM = "Platform"
    CLOUD = "Cloud"
    DATABASE = "Database"
    DEVOPS = "DevOps"
    METHODOLOGY = "Methodology"
    DOMAIN = "Domain"
    SOFT_SKILL = "Soft Skill"
    CERTIFICATION = "Certification"
    ARCHITECTURE = "Architecture"


@dataclass
class SkillEntry:
    """
    Represents a skill in the taxonomy.
    
    Attributes:
        canonical_name: The official/canonical name of the skill
        category: The skill category
        aliases: List of known aliases/synonyms
        parent_skill: Parent skill for framework/tool hierarchy (e.g., "Spring" -> "Java")
        variants: Common spelling variants or abbreviations
    """
    canonical_name: str
    category: SkillCategory
    aliases: List[str] = field(default_factory=list)
    parent_skill: Optional[str] = None
    variants: List[str] = field(default_factory=list)


@dataclass
class SkillMatch:
    """
    Represents a detected skill match with metadata.
    
    Attributes:
        skill_name: Canonical skill name
        category: Skill category
        match_type: Type of match (exact/fuzzy/context)
        confidence_score: Confidence score (0.0 - 1.0)
        evidence_text: Text that triggered the match
        start_pos: Start position in original text
        end_pos: End position in original text
    """
    skill_name: str
    category: str
    match_type: MatchType
    confidence_score: float
    evidence_text: str
    start_pos: int = 0
    end_pos: int = 0


# =============================================================================
# SKILLS TAXONOMY
# =============================================================================

# Initialize the skills taxonomy with comprehensive IT skills
SKILLS_TAXONOMY: List[SkillEntry] = [
    # Programming Languages
    SkillEntry("Python", SkillCategory.PROGRAMMING_LANGUAGE, aliases=["py"], variants=["python3", "python 3"]),
    SkillEntry("Java", SkillCategory.PROGRAMMING_LANGUAGE, aliases=["j2ee", "jsp", "servlet"], variants=["java8", "java11", "java17"]),
    SkillEntry("JavaScript", SkillCategory.PROGRAMMING_LANGUAGE, aliases=["js", "ecmascript"], variants=["javascript es6", "es6"]),
    SkillEntry("TypeScript", SkillCategory.PROGRAMMING_LANGUAGE, aliases=["ts"]),
    SkillEntry("C", SkillCategory.PROGRAMMING_LANGUAGE, aliases=[], variants=["c language"]),
    SkillEntry("C++", SkillCategory.PROGRAMMING_LANGUAGE, aliases=["cpp"]),
    SkillEntry("C#", SkillCategory.PROGRAMMING_LANGUAGE, aliases=["csharp", "cs"]),
    SkillEntry(".NET", SkillCategory.FRAMEWORK, aliases=["dotnet"]),
    SkillEntry("Go", SkillCategory.PROGRAMMING_LANGUAGE, aliases=["golang"], variants=["go language"]),
    SkillEntry("Rust", SkillCategory.PROGRAMMING_LANGUAGE, aliases=[]),
    SkillEntry("Ruby", SkillCategory.PROGRAMMING_LANGUAGE, aliases=[]),
    SkillEntry("PHP", SkillCategory.PROGRAMMING_LANGUAGE, aliases=[]),
    SkillEntry("Scala", SkillCategory.PROGRAMMING_LANGUAGE, aliases=[]),
    SkillEntry("Kotlin", SkillCategory.PROGRAMMING_LANGUAGE, aliases=[]),
    SkillEntry("Swift", SkillCategory.PROGRAMMING_LANGUAGE, aliases=[]),
    SkillEntry("R", SkillCategory.PROGRAMMING_LANGUAGE, aliases=["r language"]),
    
    # Frameworks - Java Ecosystem
    SkillEntry("Spring Boot", SkillCategory.FRAMEWORK, aliases=["spring-boot", "springboot"], parent_skill="Java"),
    SkillEntry("Spring", SkillCategory.FRAMEWORK, aliases=["spring framework"], parent_skill="Java"),
    SkillEntry("Hibernate", SkillCategory.FRAMEWORK, aliases=[], parent_skill="Java"),
    SkillEntry("Struts", SkillCategory.FRAMEWORK, aliases=[], parent_skill="Java"),
    
    # Frameworks - JavaScript/TypeScript Ecosystem
    SkillEntry("React", SkillCategory.FRAMEWORK, aliases=["reactjs", "react.js"], parent_skill="JavaScript"),
    SkillEntry("Angular", SkillCategory.FRAMEWORK, aliases=["angularjs", "angular.js"], parent_skill="TypeScript"),
    SkillEntry("Vue.js", SkillCategory.FRAMEWORK, aliases=["vue", "vuejs"], parent_skill="JavaScript"),
    SkillEntry("Next.js", SkillCategory.FRAMEWORK, aliases=["nextjs", "next"], parent_skill="JavaScript"),
    SkillEntry("Node.js", SkillCategory.FRAMEWORK, aliases=["node", "nodejs", "node.js"], parent_skill="JavaScript"),
    SkillEntry("Express.js", SkillCategory.FRAMEWORK, aliases=["express", "expressjs"], parent_skill="JavaScript"),
    SkillEntry("NestJS", SkillCategory.FRAMEWORK, aliases=["nest", "nestjs"], parent_skill="TypeScript"),
    
    # Python Frameworks
    SkillEntry("Django", SkillCategory.FRAMEWORK, aliases=[], parent_skill="Python"),
    SkillEntry("Flask", SkillCategory.FRAMEWORK, aliases=[], parent_skill="Python"),
    SkillEntry("FastAPI", SkillCategory.FRAMEWORK, aliases=["fastapi"], parent_skill="Python"),
    SkillEntry("Pandas", SkillCategory.LIBRARY, aliases=[], parent_skill="Python"),
    SkillEntry("NumPy", SkillCategory.LIBRARY, aliases=["numpy"], parent_skill="Python"),
    SkillEntry("Scikit-learn", SkillCategory.LIBRARY, aliases=["sklearn", "scikit"], parent_skill="Python"),
    SkillEntry("TensorFlow", SkillCategory.LIBRARY, aliases=[], parent_skill="Python"),
    SkillEntry("PyTorch", SkillCategory.LIBRARY, aliases=["pytorch"], parent_skill="Python"),
    
    # Cloud Platforms
    SkillEntry("AWS", SkillCategory.CLOUD, aliases=["amazon web services", "amazon aws"], 
               variants=["aws cloud", "amazon aws services"]),
    SkillEntry("Azure", SkillCategory.CLOUD, aliases=["microsoft azure", "azure cloud"]),
    SkillEntry("GCP", SkillCategory.CLOUD, aliases=["google cloud", "google cloud platform", "google cloud platform"]),
    
    # DevOps Tools
    SkillEntry("Docker", SkillCategory.TOOL, aliases=["docker container", "docker containers"]),
    SkillEntry("Kubernetes", SkillCategory.TOOL, aliases=["k8s", "kube", "k8"]),
    SkillEntry("Jenkins", SkillCategory.TOOL, aliases=["jenkins ci"]),
    SkillEntry("GitLab CI", SkillCategory.TOOL, aliases=["gitlab ci", "gitlab"]),
    SkillEntry("GitHub Actions", SkillCategory.TOOL, aliases=["github actions", "gh actions"]),
    SkillEntry("CircleCI", SkillCategory.TOOL, aliases=["circle ci"]),
    SkillEntry("Terraform", SkillCategory.TOOL, aliases=[]),
    SkillEntry("Ansible", SkillCategory.TOOL, aliases=[]),
    SkillEntry("AWS CloudFormation", SkillCategory.TOOL, aliases=["cloudformation"], parent_skill="AWS"),
    SkillEntry("Helm", SkillCategory.TOOL, aliases=[]),
    
    # Version Control
    SkillEntry("Git", SkillCategory.TOOL, aliases=["git version control"]),
    
    # Databases - SQL
    SkillEntry("PostgreSQL", SkillCategory.DATABASE, aliases=["postgres", "psql"]),
    SkillEntry("MySQL", SkillCategory.DATABASE, aliases=["mysql database"]),
    SkillEntry("SQL Server", SkillCategory.DATABASE, aliases=["ms sql", "mssql", "microsoft sql server"]),
    SkillEntry("Oracle", SkillCategory.DATABASE, aliases=["oracle db", "oracle database"]),
    SkillEntry("SQLite", SkillCategory.DATABASE, aliases=["sqlite3"]),
    
    # Databases - NoSQL
    SkillEntry("MongoDB", SkillCategory.DATABASE, aliases=["mongodb", "mongo"]),
    SkillEntry("Redis", SkillCategory.DATABASE, aliases=["redis cache"]),
    SkillEntry("Cassandra", SkillCategory.DATABASE, aliases=["apache cassandra"]),
    SkillEntry("DynamoDB", SkillCategory.DATABASE, aliases=["aws dynamodb"], parent_skill="AWS"),
    
    # Methodologies
    SkillEntry("Agile", SkillCategory.METHODOLOGY, aliases=["agile methodology"]),
    SkillEntry("Scrum", SkillCategory.METHODOLOGY, aliases=[]),
    SkillEntry("Kanban", SkillCategory.METHODOLOGY, aliases=[]),
    SkillEntry("DevOps", SkillCategory.METHODOLOGY, aliases=["devops methodology"]),
    SkillEntry("CI/CD", SkillCategory.METHODOLOGY, aliases=["cicd", "ci cd"]),
    SkillEntry("SRE", SkillCategory.METHODOLOGY, aliases=["site reliability engineering"]),
    
    # Data Engineering
    SkillEntry("Apache Kafka", SkillCategory.TOOL, aliases=["kafka"], variants=["kafka streams"]),
    SkillEntry("Apache Spark", SkillCategory.TOOL, aliases=["spark", "pyspark"]),
    SkillEntry("Apache Hadoop", SkillCategory.TOOL, aliases=["hadoop"]),
    SkillEntry("Airflow", SkillCategory.TOOL, aliases=["apache airflow"]),
    SkillEntry("Snowflake", SkillCategory.TOOL, aliases=[]),
    SkillEntry("Databricks", SkillCategory.TOOL, aliases=[]),
    
    # Data Visualization
    SkillEntry("Power BI", SkillCategory.TOOL, aliases=["powerbi", "power bi"]),
    SkillEntry("Tableau", SkillCategory.TOOL, aliases=[]),
    
    # API & Integration
    SkillEntry("REST API", SkillCategory.TOOL, aliases=["rest", "restful api", "rest api"]),
    SkillEntry("GraphQL", SkillCategory.TOOL, aliases=["graphql api"]),
    SkillEntry("gRPC", SkillCategory.TOOL, aliases=["grpc"]),
    
    # Testing
    SkillEntry("Selenium", SkillCategory.TOOL, aliases=["selenium webdriver"]),
    SkillEntry("JUnit", SkillCategory.TOOL, aliases=["junit5", "junit 5"]),
    SkillEntry("Pytest", SkillCategory.TOOL, aliases=["pytest testing"]),
    SkillEntry("Cypress", SkillCategory.TOOL, aliases=["cypress io"]),
    
    # Other Common Skills
    SkillEntry("Linux", SkillCategory.TOOL, aliases=["linux os", "linux server"]),
    SkillEntry("Bash", SkillCategory.TOOL, aliases=["bash scripting", "shell scripting"]),
    SkillEntry("RESTful Services", SkillCategory.TOOL, aliases=[]),
    SkillEntry("Microservices", SkillCategory.ARCHITECTURE, aliases=["microservice architecture"]),
    SkillEntry("Machine Learning", SkillCategory.DOMAIN, aliases=["ml", "mlops"]),
    SkillEntry("Data Science", SkillCategory.DOMAIN, aliases=["data analytics"]),
    SkillEntry("Cybersecurity", SkillCategory.DOMAIN, aliases=["infosec", "security"]),
    SkillEntry("Active Directory", SkillCategory.TOOL, aliases=["ad", "azure ad"]),
    SkillEntry("Salesforce", SkillCategory.PLATFORM, aliases=[]),
    SkillEntry("ServiceNow", SkillCategory.PLATFORM, aliases=[]),
    SkillEntry("SAP", SkillCategory.PLATFORM, aliases=["sap erp"]),
    
    # Healthcare IT Skills
    SkillEntry("HL7", SkillCategory.DOMAIN, aliases=["hl7 v2", "hl7 v2.x", "hl7 version 2", "hl7 messaging", "hl7 interface"]),
    SkillEntry("HL7 FHIR", SkillCategory.DOMAIN, aliases=["fhir", "fast healthcare interoperability resources", "hl7 fhir r4", "fhir resources"]),
    SkillEntry("CDA", SkillCategory.DOMAIN, aliases=["clinical document architecture", "cda documents", "cda standards"]),
    SkillEntry("LOINC", SkillCategory.DOMAIN, aliases=["lonic", "logical observation identifiers names and codes"]),
    SkillEntry("SNOMED", SkillCategory.DOMAIN, aliases=["snomed ct", "snomed clinical terms"]),
    SkillEntry("RxNorm", SkillCategory.DOMAIN, aliases=["rxnorm medication", "rxnorm terminology"]),
    SkillEntry("HIE", SkillCategory.DOMAIN, aliases=["health information exchange", "healthcare interoperability"]),
    SkillEntry("IHE", SkillCategory.DOMAIN, aliases=["integrating the healthcare enterprise", "ihe profiles"]),
    SkillEntry("Health Information Exchange", SkillCategory.DOMAIN, aliases=["hie technology", "health data exchange"]),
    SkillEntry("Rhapsody", SkillCategory.TOOL, aliases=["rhapsody integration engine", "rhapsody developer", "rhapsody admin", "health rhapsody"]),
    SkillEntry("ESB", SkillCategory.TOOL, aliases=["enterprise service bus", "health enterprise service bus", "hesb"]),
    SkillEntry("Health IT", SkillCategory.DOMAIN, aliases=["healthcare it", "health informatics", "healthcare technology"]),
    SkillEntry("EHR", SkillCategory.DOMAIN, aliases=["electronic health record", "electronic medical record", "emr", "electronic health records"]),
    SkillEntry("HIPAA", SkillCategory.DOMAIN, aliases=["hipaa compliance", "hipaa regulations"]),
    SkillEntry("SOAP", SkillCategory.TOOL, aliases=["soap web services", "soap api"]),
    SkillEntry("RESTful Services", SkillCategory.TOOL, aliases=["rest services", "restful web services"]),
    SkillEntry("JSON", SkillCategory.DATABASE, aliases=["json data", "json format"]),
    SkillEntry("XML", SkillCategory.DATABASE, aliases=["xml data", "xml format", "xml messaging"]),
    SkillEntry("TCP/IP", SkillCategory.TOOL, aliases=["tcp", "tcp connections", "tcp-ip"]),
    SkillEntry("TLS", SkillCategory.TOOL, aliases=["tls encryption", "transport layer security", "ssl", "tls security"]),
    SkillEntry("OAuth", SkillCategory.TOOL, aliases=["oauth 2.0", "oauth authentication", "oauth2"]),
    SkillEntry("Mutual Authentication", SkillCategory.TOOL, aliases=["mutual tls", "mtls", "certificate authentication"]),
    SkillEntry("LLP", SkillCategory.TOOL, aliases=["llp protocol", "lower layer protocol"]),
    SkillEntry("Interface Engine", SkillCategory.TOOL, aliases=["integration engine", "healthcare interface engine"]),
    SkillEntry("MDM", SkillCategory.DOMAIN, aliases=["master data management", "healthcare mdm"]),
    SkillEntry("API", SkillCategory.TOOL, aliases=["application programming interface", "web api"]),
    SkillEntry("Web Services", SkillCategory.TOOL, aliases=["web services"]),
    SkillEntry("Integration", SkillCategory.METHODOLOGY, aliases=["system integration", "data integration", "application integration"]),
    SkillEntry("Data Hub", SkillCategory.TOOL, aliases=["health data hub", "enterprise data hub"]),
    SkillEntry("Certificate Management", SkillCategory.TOOL, aliases=["ssl certificates", "tls certificates", "certificate renewal"]),
]

# =============================================================================
# MATCHING CONFIGURATION
# =============================================================================

# Minimum similarity threshold for fuzzy matching (85%)
FUZZY_MATCH_THRESHOLD = 0.85

# Action verbs that indicate skill usage
ACTION_VERBS: Set[str] = {
    "built", "developed", "implemented", "designed", "deployed",
    "integrated", "created", "engineered", "architected", "constructed",
    "programmed", "coded", "coded", "scripted", "automated",
    "maintained", "optimized", "improved", "enhanced", "refactored",
    "debugged", "tested", "validated", "verified", "reviewed",
    "analyzed", "investigated", "researched", "evaluated",
    "managed", "led", "coordinated", "supervised", "mentored",
    "configured", "installed", "administered", "monitored"
}


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def _calculate_similarity(str1: str, str2: str) -> float:
    """Calculate similarity ratio between two strings using SequenceMatcher."""
    s1 = str1.lower().strip()
    s2 = str2.lower().strip()
    if s1 == s2:
        return 1.0
    return SequenceMatcher(None, s1, s2).ratio()


def _tokenize(text: str) -> List[str]:
    """Tokenize text into words."""
    return re.findall(r'\b\w+\b', text.lower())


def _find_token_boundaries(text: str, start: int, end: int) -> Tuple[int, int]:
    """Expand match to full token boundaries."""
    while start > 0 and re.match(r'\w', text[start - 1]):
        start -= 1
    while end < len(text) and re.match(r'\w', text[end]):
        end += 1
    return start, end


def _get_context_window(text: str, start: int, end: int, window_size: int = 100) -> str:
    """Extract context window around a match."""
    context_start = max(0, start - window_size)
    context_end = min(len(text), end + window_size)
    context = text[context_start:context_end]
    if context_start > 0:
        context = "..." + context
    if context_end < len(text):
        context = context + "..."
    return context


# =============================================================================
# CORE MATCHING FUNCTIONS
# =============================================================================

def _exact_match(text: str, skill_entry: SkillEntry) -> List[SkillMatch]:
    """Perform exact matching for a skill entry."""
    matches = []
    search_terms = [skill_entry.canonical_name] + skill_entry.aliases + skill_entry.variants
    
    for term in search_terms:
        term_lower = term.lower()
        
        # Check if this term could be a substring of a larger word (e.g., "js" in "Node.js")
        # Short terms (1-4 chars) or terms containing only word chars need special handling
        needs_protection = len(term_lower) <= 4 or not any(c in term_lower for c in ['+', '#', '.', ' '])
        
        if needs_protection:
            # Use negative lookbehind/lookahead to prevent partial matches
            # This prevents "js" from matching in "Node.js"
            pattern = re.compile(
                r'(?<![a-zA-Z0-9])' + re.escape(term_lower) + r'(?![a-zA-Z0-9])',
                re.IGNORECASE
            )
        else:
            # Standard pattern for terms with special chars or spaces
            pattern = re.compile(
                r'(?<![a-zA-Z0-9])' + re.escape(term_lower) + r'(?![a-zA-Z0-9])',
                re.IGNORECASE
            )
        
        for match in pattern.finditer(text):
            start, end = _find_token_boundaries(text, match.start(), match.end())
            
            # Additional check: ensure short terms are not part of longer words
            safe_match = True
            if len(term_lower) <= 2:
                # For very short terms like "C" or "js", check adjacent chars
                # Don't match if preceded/followed by special chars like ., +, #
                if start > 0 and text[start - 1] in ['.', '+', '#']:
                    safe_match = False
                if end < len(text) and text[end] in ['.', '+', '#']:
                    safe_match = False
            elif len(term_lower) <= 4:
                # For short terms like "ts", check if they're part of a dotted name
                # e.g., "Node.js" contains "js" but we shouldn't match it
                # Check if preceded by a non-space character (likely part of a larger token)
                if start > 0 and text[start - 1] not in [' ', '\t', '\n']:
                    safe_match = False
                # Check if followed by a non-space character
                if end < len(text) and text[end] not in [' ', '\t', '\n']:
                    safe_match = False
            
            if safe_match:
                is_canonical = term_lower == skill_entry.canonical_name.lower()
                confidence = 0.95 if is_canonical else 0.9
                
                matches.append(SkillMatch(
                    skill_name=skill_entry.canonical_name,
                    category=skill_entry.category.value,
                    match_type=MatchType.EXACT,
                    confidence_score=confidence,
                    evidence_text=_get_context_window(text, start, end),
                    start_pos=start,
                    end_pos=end
                ))
    
    return matches


def _fuzzy_match(text: str, skill_entry: SkillEntry) -> List[SkillMatch]:
    """Perform fuzzy matching for a skill entry."""
    matches = []
    tokens = _tokenize(text)
    text_lower = text.lower()
    search_terms = [skill_entry.canonical_name] + skill_entry.aliases + skill_entry.variants
    
    for term in search_terms:
        term_lower = term.lower()
        
        # Skip fuzzy matching for:
        # 1. Short terms (1-2 chars) - avoid false positives like C, R
        # 2. Multi-word terms - these are meant for exact matching only
        if len(term_lower) <= 2 or ' ' in term_lower:
            continue
            
        for token in tokens:
            # Skip short tokens
            if len(token) <= 2:
                continue
            # Skip tokens with special characters
            if any(c in token for c in ['+', '#', '.']):
                continue
            
            similarity = _calculate_similarity(token, term_lower)
            
            if similarity >= FUZZY_MATCH_THRESHOLD:
                token_pattern = re.compile(r'\b' + re.escape(token) + r'\b', re.IGNORECASE)
                token_match = token_pattern.search(text_lower)
                
                if token_match:
                    start, end = _find_token_boundaries(text, token_match.start(), token_match.end())
                    confidence = min(0.85, similarity)
                    if len(term) > 3:
                        confidence += 0.05
                    
                    matches.append(SkillMatch(
                        skill_name=skill_entry.canonical_name,
                        category=skill_entry.category.value,
                        match_type=MatchType.FUZZY,
                        confidence_score=min(0.85, confidence),
                        evidence_text=_get_context_window(text, start, end),
                        start_pos=start,
                        end_pos=end
                    ))
    
    return matches


def _detect_context_matches(text: str, skill_entries: List[SkillEntry], all_matches: List[SkillMatch]) -> List[SkillMatch]:
    """Detect skills inferred from action verbs + tools/frameworks."""
    matches = []
    
    # Build set of already found skills
    found_skills = {m.skill_name for m in all_matches}
    
    framework_tools = {
        entry.canonical_name.lower(): entry
        for entry in skill_entries
        if entry.category in [SkillCategory.FRAMEWORK, SkillCategory.TOOL, SkillCategory.LIBRARY]
    }
    
    context_patterns = [
        re.compile(
            r'\b(' + '|'.join(ACTION_VERBS) + r')\b'
            r'[^.]{0,50}'
            r'(?:using|with|utilizing|leveraging|via|through)\s+'
            r'([A-Za-z][A-Za-z0-9\s\-\.]+)',
            re.IGNORECASE
        ),
    ]
    
    for pattern in context_patterns:
        for match in pattern.finditer(text):
            verb = match.group(1)
            tool_text = match.group(2).strip()
            
            if tool_text.lower() in framework_tools:
                entry = framework_tools[tool_text.lower()]
                verb_strength = 1.0 if verb.lower() in {"built", "developed", "implemented"} else 0.8
                confidence = min(0.95, 0.75 + verb_strength * 0.1 + 0.1)
                
                context_match = SkillMatch(
                    skill_name=entry.canonical_name,
                    category=entry.category.value,
                    match_type=MatchType.CONTEXT,
                    confidence_score=confidence,
                    evidence_text=_get_context_window(text, match.start(), match.end()),
                    start_pos=match.start(),
                    end_pos=match.end()
                )
                matches.append(context_match)
                
                # Only add parent skill if it's not already explicitly mentioned in the text
                # Parent skills should only be inferred from context, not from exact matches
                if entry.parent_skill and entry.parent_skill not in found_skills:
                    # Check if parent skill is explicitly mentioned via exact match
                    parent_explicitly_mentioned = any(
                        m.skill_name == entry.parent_skill and m.match_type == MatchType.EXACT
                        for m in all_matches
                    )
                    if not parent_explicitly_mentioned:
                        parent_match = SkillMatch(
                            skill_name=entry.parent_skill,
                            category=SkillCategory.PROGRAMMING_LANGUAGE.value,
                            match_type=MatchType.CONTEXT,
                            confidence_score=confidence * 0.9,
                            evidence_text=_get_context_window(text, match.start(), match.end()),
                            start_pos=match.start(),
                            end_pos=match.end()
                        )
                        matches.append(parent_match)
    
    return matches


def _apply_disambiguation(matches: List[SkillMatch]) -> List[SkillMatch]:
    """Apply disambiguation rules to resolve conflicting matches."""
    alias_groups: Dict[str, Set[str]] = {}
    for entry in SKILLS_TAXONOMY:
        group = {entry.canonical_name}
        group.update(entry.aliases)
        for alias in entry.aliases:
            alias_groups[alias.lower()] = group
        alias_groups[entry.canonical_name.lower()] = group
    
    skill_groups: Dict[str, List[SkillMatch]] = {}
    for match in matches:
        if match.skill_name not in skill_groups:
            skill_groups[match.skill_name] = []
        skill_groups[match.skill_name].append(match)
    
    skills_to_remove = set()
    found_skills = set(skill_groups.keys())
    
    # Remove aliases: If React found, remove React.js
    for match in matches:
        if match.skill_name in alias_groups:
            group = alias_groups[match.skill_name]
            for alias in group:
                if alias != match.skill_name and alias.lower() in found_skills:
                    skills_to_remove.add(alias)
    
    # Remove less specific related skills when more specific ones are found
    # Example: If "Spring Boot" is found, remove "Spring" since they're related
    # and Spring Boot is more specific
    for match in matches:
        if match.match_type == MatchType.EXACT:
            # Get parent_skill for the matched skill
            match_entry = next((e for e in SKILLS_TAXONOMY if e.canonical_name == match.skill_name), None)
            match_parent = match_entry.parent_skill if match_entry else None
            
            for entry in SKILLS_TAXONOMY:
                if entry.canonical_name == match.skill_name:
                    continue  # Skip self
                
                # Check if this entry is a less specific version of the matched skill
                if entry.parent_skill == match.skill_name:
                    # entry is a parent of match (e.g., Spring is parent of Spring Boot)
                    # Don't remove the parent in this case
                    pass
                elif match_parent and entry.parent_skill == match_parent and match.skill_name != entry.canonical_name:
                    # Same parent, different child - prefer longer name (more specific)
                    if len(match.skill_name) > len(entry.canonical_name):
                        # Current match is more specific, remove the other
                        if entry.canonical_name in found_skills:
                            skills_to_remove.add(entry.canonical_name)
    
    # Note: We do NOT remove parent skills when child skills are found.
    # Both are valid skills - e.g., knowing Spring Boot implies knowing Java,
    # but Java is still a distinct skill that should be listed.
    
    disambiguated = []
    for skill_name, skill_matches in skill_groups.items():
        if skill_name in skills_to_remove:
            continue
        best_match = max(skill_matches, key=lambda m: m.confidence_score)
        disambiguated.append(best_match)
    
    disambiguated.sort(key=lambda m: m.confidence_score, reverse=True)
    return disambiguated


def _deduplicate_matches(matches: List[SkillMatch]) -> List[SkillMatch]:
    """Deduplicate skill matches, keeping highest confidence."""
    skill_groups: Dict[str, List[SkillMatch]] = {}
    for match in matches:
        if match.skill_name not in skill_groups:
            skill_groups[match.skill_name] = []
        skill_groups[match.skill_name].append(match)
    
    deduplicated = []
    for skill_name, skill_matches in skill_groups.items():
        best_match = max(skill_matches, key=lambda m: m.confidence_score)
        deduplicated.append(best_match)
    
    deduplicated.sort(key=lambda m: m.confidence_score, reverse=True)
    return deduplicated


# =============================================================================
# MAIN EXTRACTION FUNCTION
# =============================================================================

def extract_skills_taxonomy(resume_text: str) -> List[SkillMatch]:
    """Main function to extract skills using taxonomy-based matching."""
    all_matches: List[SkillMatch] = []
    
    # 1. Exact Matching
    for entry in SKILLS_TAXONOMY:
        exact_matches = _exact_match(resume_text, entry)
        all_matches.extend(exact_matches)
    
    # 2. Fuzzy Matching (only for skills not found exactly)
    exact_found_skills = {m.skill_name for m in all_matches if m.match_type == MatchType.EXACT}
    
    for entry in SKILLS_TAXONOMY:
        if entry.canonical_name not in exact_found_skills:
            fuzzy_matches = _fuzzy_match(resume_text, entry)
            all_matches.extend(fuzzy_matches)
    
    # 3. Context-Based Matching
    context_matches = _detect_context_matches(resume_text, SKILLS_TAXONOMY, all_matches)
    all_matches.extend(context_matches)
    
    # 4. Disambiguation
    disambiguated = _apply_disambiguation(all_matches)
    
    # 5. Deduplicate
    return _deduplicate_matches(disambiguated)


def extract_skills_simple(resume_text: str) -> List[str]:
    """Simple skill extraction that returns a list of skill names."""
    matches = extract_skills_taxonomy(resume_text)
    return [m.skill_name for m in matches]


def extract_skills_with_details(resume_text: str) -> List[Dict]:
    """Extract skills with full metadata for downstream processing."""
    matches = extract_skills_taxonomy(resume_text)
    
    result = []
    for match in matches:
        result.append({
            "skill_name": match.skill_name,
            "category": match.category,
            "match_type": match.match_type.value,
            "confidence_score": round(match.confidence_score, 3),
            "evidence_text": match.evidence_text.strip()
        })
    
    return result


# =============================================================================
# EXAMPLE USAGE AND TESTING
# =============================================================================

if __name__ == "__main__":
    example_resume = """
    Senior Software Engineer with 8+ years of experience in full-stack development.
    
    SKILLS:
    - Programming: Python, Java, JavaScript, TypeScript, C++
    - Frameworks: React, Spring Boot, Django, Express.js
    - Cloud: AWS, Azure, GCP
    - DevOps: Docker, Kubernetes, Jenkins, GitHub Actions
    - Databases: PostgreSQL, MongoDB, Redis
    
    EXPERIENCE:
    - Built RESTful APIs using Spring Boot and PostgreSQL
    - Developed microservices architecture using Docker and Kubernetes on AWS
    - Implemented real-time data processing with Apache Kafka
    - Designed and deployed CI/CD pipelines using Jenkins and GitHub Actions
    - Integrated machine learning models using TensorFlow and PyTorch
    - Created dynamic frontend applications with React and TypeScript
    """
    
    print("=" * 80)
    print("TAXONOMY-BASED SKILLS EXTRACTION")
    print("=" * 80)
    print()
    
    print("Extracting skills from example resume...")
    skills_detailed = extract_skills_with_details(example_resume)
    
    print(f"\nFound {len(skills_detailed)} unique skills:\n")
    
    for skill in skills_detailed:
        print(f"  * {skill['skill_name']} ({skill['category']})")
        print(f"    Match Type: {skill['match_type']}")
        print(f"    Confidence: {skill['confidence_score']:.2%}")
        evidence = skill['evidence_text']
        print(f"    Evidence: \"{evidence[:80]}...\"" if len(evidence) > 80 else f"    Evidence: \"{evidence}\"")
        print()
    
    print("\n" + "-" * 40)
    print("Simple skill list:")
    print(extract_skills_simple(example_resume))
    
    print("\n" + "=" * 80)
    print("EDGE CASE TESTING")
    print("=" * 80)
    
    edge_cases = [
        ("C programming language", ["C"]),
        ("C++ and C# experience", ["C++", "C#"]),
        ("Node.js and Node framework", ["Node.js"]),
        ("Using Java Spring Boot", ["Spring Boot", "Java"]),
        ("React.js built with love", ["React"]),
    ]
    
    for test_text, expected in edge_cases:
        skills = extract_skills_simple(test_text)
        print(f"\nText: \"{test_text}\"")
        print(f"Expected: {expected}")
        print(f"Detected: {skills}")
        if set(skills) == set(expected):
            print("[PASS]")
        else:
            print("[FAIL]")
        print()

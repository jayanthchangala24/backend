import google.generativeai as genai
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import RequirementMatrix, RequirementMatch, EvidenceSnippet, JDStructure, ParsedResume
from skills_extractor import SKILLS_TAXONOMY, extract_skills_simple
from parsers import _normalize_skill_name

genai.configure(api_key=os.getenv("GEMINI_API_KEY", "your-api-key-here"))


def _skill_matches_requirement(skill_name: str, requirement_text: str) -> bool:
    """Check if a skill matches a requirement using taxonomy-based matching."""
    skill_lower = skill_name.lower()
    req_lower = requirement_text.lower()
    
    # Direct match
    if skill_lower in req_lower:
        return True
    
    # Check against taxonomy
    for entry in SKILLS_TAXONOMY:
        # Check if skill is in this entry's aliases or variants
        all_terms = [entry.canonical_name.lower()] + [a.lower() for a in entry.aliases] + [v.lower() for v in entry.variants]
        
        # Check if requirement contains any of the skill's terms
        for term in all_terms:
            if term in req_lower:
                # Check if requirement also mentions the canonical name
                if entry.canonical_name.lower() in req_lower or term in req_lower:
                    return True
        
        # Check reverse: if requirement mentions a skill term that matches this taxonomy entry
        for term in all_terms:
            if term in skill_lower:
                # Check if requirement text contains related terms
                if any(related in req_lower for related in all_terms if related != term):
                    return True
    
    return False


def _get_skill_match_score(skill_name: str, requirement_text: str) -> float:
    """Get match score between a skill and requirement."""
    if _skill_matches_requirement(skill_name, requirement_text):
        return 100.0
    
    # Fuzzy matching for partial matches
    from difflib import SequenceMatcher
    skill_lower = skill_name.lower()
    req_lower = requirement_text.lower()
    
    similarity = SequenceMatcher(None, skill_lower, req_lower).ratio()
    return similarity * 100


def match_requirements(jd_structure: JDStructure, parsed_resume: ParsedResume, jd_skills: list = None, resume_skills: list = None) -> RequirementMatrix:
    """Match JD requirements to resume evidence with optimized scoring."""
    import re
    
    matches = []

    # Use provided skills or extract from resume
    if resume_skills is None:
        resume_skills = parsed_resume.sections.skills
    
    if jd_skills is None:
        jd_skills = jd_structure.jd_skills if jd_structure.jd_skills else []
    
    # Normalize all skill names for consistent matching
    resume_skills_normalized = set(_normalize_skill_name(s) for s in resume_skills)
    jd_skills_normalized = set(_normalize_skill_name(s) for s in jd_skills)
    
    # Build a comprehensive set of all skills from both JD and resume
    all_skills_normalized = resume_skills_normalized | jd_skills_normalized
    
    # Combine all resume text for better matching
    all_resume_text = " ".join([
        " ".join(parsed_resume.sections.skills),
        " ".join(parsed_resume.sections.tools),
        " ".join(parsed_resume.sections.projects),
        " ".join(parsed_resume.sections.responsibilities),
        " ".join(parsed_resume.sections.achievements),
        " ".join(parsed_resume.sections.certifications)
    ]).lower()
    
    # Skill synonyms and related terms for better matching
    skill_synonyms = {
        'python': ['python', 'py', 'django', 'flask', 'pandas', 'numpy', 'scikit'],
        'java': ['java', 'spring', 'j2ee', 'jsp', 'servlet'],
        'javascript': ['javascript', 'js', 'ecmascript', 'typescript', 'ts', 'node', 'react', 'angular', 'vue'],
        'aws': ['aws', 'amazon web services', 's3', 'ec2', 'lambda', 'cloud'],
        'sql': ['sql', 'mysql', 'postgresql', 'oracle', 'database', 'db'],
        'docker': ['docker', 'container', 'containers', 'kubernetes', 'k8s'],
        'agile': ['agile', 'scrum', 'sprint', 'kanban', 'sdlc'],
        'devops': ['devops', 'ci/cd', 'jenkins', 'gitlab', 'deployment'],
        'api': ['api', 'rest', 'graphql', 'microservices', 'web services'],
        'testing': ['testing', 'test', 'qa', 'selenium', 'junit', 'pytest'],
        'security': ['security', 'cybersecurity', 'nist', 'fedramp', 'hipaa', 'compliance']
    }
    
    def extract_keywords(text):
        """Extract meaningful keywords from text."""
        # Remove common stop words
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'should', 'could', 'may', 'might', 'must', 'can'}
        words = re.findall(r'\b[a-z]{3,}\b', text.lower())
        return [w for w in words if w not in stop_words]
    
    def calculate_similarity(req_text, resume_text):
        """Calculate similarity between requirement and resume text."""
        req_keywords = set(extract_keywords(req_text))
        resume_keywords = set(extract_keywords(resume_text))
        
        if not req_keywords:
            return 0.0
        
        # Direct keyword match
        direct_matches = req_keywords & resume_keywords
        direct_score = len(direct_matches) / len(req_keywords) if req_keywords else 0
        
        # Synonym matching
        synonym_matches = 0
        for req_word in req_keywords:
            for skill, synonyms in skill_synonyms.items():
                if req_word in synonyms:
                    for syn in synonyms:
                        if syn in resume_keywords:
                            synonym_matches += 1
                            break
        
        synonym_score = min(synonym_matches / len(req_keywords), 1.0) if req_keywords else 0
        
        # Combined score (weighted: 70% direct, 30% synonym)
        return (direct_score * 0.7 + synonym_score * 0.3) * 100

    for req in jd_structure.requirements:
        req_lower = req.description.lower()
        req_keywords = extract_keywords(req_lower)

        evidence = []
        match_scores = []  # Track scores from different sources

        # Special handling for experience requirements
        if 'year' in req_lower and ('experience' in req_lower or 'exp' in req_lower):
            # Extract required years from requirement text
            exp_match = re.search(r'(\d+)\+?\s*years?', req_lower)
            if exp_match and parsed_resume.sections.years_experience is not None:
                required_years = int(exp_match.group(1))
                candidate_years = parsed_resume.sections.years_experience

                if candidate_years >= required_years:
                    # Full match
                    match_pct = 100.0
                    evidence.append(EvidenceSnippet(
                        text=f"Experience: {candidate_years} years (meets {required_years}+ year requirement)",
                        source="Calculated Experience",
                        depth_factor=5  # High confidence
                    ))
                elif candidate_years >= required_years * 0.8:
                    # Partial match (80% of requirement)
                    match_pct = 75.0
                    evidence.append(EvidenceSnippet(
                        text=f"Experience: {candidate_years} years (close to {required_years}+ year requirement)",
                        source="Calculated Experience",
                        depth_factor=4
                    ))
                else:
                    # Below requirement
                    match_pct = max(candidate_years / required_years * 100, 10)  # Minimum 10%
                    evidence.append(EvidenceSnippet(
                        text=f"Experience: {candidate_years} years (below {required_years}+ year requirement)",
                        source="Calculated Experience",
                        depth_factor=3
                    ))

                # Skip other matching logic for experience requirements
                notes = f"Experience requirement: {required_years}+ years, candidate has {candidate_years} years"
                matches.append(RequirementMatch(
                    requirement=req.description,
                    evidence=evidence[:5],
                    match_percentage=round(match_pct, 2),
                    notes=notes
                ))
                continue

        # Check skills - most important (using taxonomy-based matching)
        skill_matches = []
        for skill in parsed_resume.sections.skills:
            # Use taxonomy-based matching
            match_score = _get_skill_match_score(skill, req_lower)
            if match_score > 30:  # Lower threshold for skills
                skill_matches.append(skill)
                match_scores.append(min(match_score * 1.2, 100))  # Bonus for skill match
                evidence.append(EvidenceSnippet(
                    text=f"Skill: {skill}",
                    source="Resume Skills",
                    depth_factor=3
                ))
        
        # Also check all resume skills (including normalized ones) for additional matches
        for skill in resume_skills_normalized:
            if skill not in skill_matches:
                match_score = _get_skill_match_score(skill, req_lower)
                if match_score > 30:
                    skill_matches.append(skill)
                    match_scores.append(min(match_score * 1.2, 100))
                    evidence.append(EvidenceSnippet(
                        text=f"Skill: {skill}",
                        source="Resume Skills (normalized)",
                        depth_factor=3
                    ))
        
        # Check projects - high value
        for project in parsed_resume.sections.projects:
            similarity = calculate_similarity(req_lower, project.lower())
            if similarity > 20:
                match_scores.append(min(similarity * 1.1, 100))
                evidence.append(EvidenceSnippet(
                    text=project[:150],
                    source="Resume Projects",
                    depth_factor=4
                ))
                break
        
        # Check responsibilities
        for resp in parsed_resume.sections.responsibilities:
            similarity = calculate_similarity(req_lower, resp.lower())
            if similarity > 20:
                match_scores.append(min(similarity * 1.0, 100))
                evidence.append(EvidenceSnippet(
                    text=resp[:150],
                    source="Resume Responsibilities",
                    depth_factor=3
                ))
                break
        
        # Check achievements
        for achievement in parsed_resume.sections.achievements:
            similarity = calculate_similarity(req_lower, achievement.lower())
            if similarity > 20:
                match_scores.append(min(similarity * 0.9, 100))
                evidence.append(EvidenceSnippet(
                    text=achievement[:150],
                    source="Resume Achievements",
                    depth_factor=2
                ))
                break
        
        # Check certifications
        for cert in parsed_resume.sections.certifications:
            similarity = calculate_similarity(req_lower, cert.lower())
            if similarity > 30:
                match_scores.append(min(similarity * 0.8, 100))
                evidence.append(EvidenceSnippet(
                    text=f"Certification: {cert}",
                    source="Certifications",
                    depth_factor=2
                ))
                break
        
        # Check tools
        for tool in parsed_resume.sections.tools:
            similarity = calculate_similarity(req_lower, tool.lower())
            if similarity > 30:
                match_scores.append(min(similarity * 0.7, 100))
                evidence.append(EvidenceSnippet(
                    text=f"Tool: {tool}",
                    source="Resume Tools",
                    depth_factor=2
                ))
                break
        
        # Calculate final match percentage
        if match_scores:
            # Use weighted average with bonus for multiple evidence sources
            base_score = sum(match_scores) / len(match_scores)
            # Bonus for multiple evidence sources (up to 15% bonus)
            evidence_bonus = min(len(evidence) * 3, 15)
            match_pct = min(base_score + evidence_bonus, 100.0)
        else:
            # Partial keyword matching for low scores
            found_keywords = [kw for kw in req_keywords if kw in all_resume_text]
            if found_keywords and len(req_keywords) > 0:
                keyword_ratio = len(found_keywords) / len(req_keywords)
                match_pct = keyword_ratio * 60.0  # Max 60% for keyword-only match
                evidence.append(EvidenceSnippet(
                    text=f"Keyword match: {', '.join(found_keywords[:5])}",
                    source="Resume Text",
                    depth_factor=1
                ))
            else:
                match_pct = 0.0
        
        # Category-based adjustments (be more generous)
        if req.category == "MANDATORY":
            # Mandatory requirements get slight penalty if low match
            if match_pct < 50:
                match_pct = match_pct * 0.9
        elif req.category == "CORE":
            # Core skills get slight boost
            if match_pct > 40:
                match_pct = min(match_pct * 1.1, 100.0)
        elif req.category == "PREFERRED":
            # Preferred skills get more boost
            if match_pct > 30:
                match_pct = min(match_pct * 1.15, 100.0)
        elif req.category == "NICE TO HAVE":
            # Nice to have gets significant boost
            if match_pct > 20:
                match_pct = min(match_pct * 1.2, 100.0)
        
        # Generate notes
        if match_pct >= 85:
            notes = "Excellent match with strong evidence"
        elif match_pct >= 70:
            notes = "Strong match with good evidence"
        elif match_pct >= 50:
            notes = "Good match with adequate evidence"
        elif match_pct >= 30:
            notes = "Moderate match with some evidence"
        elif match_pct > 0:
            notes = "Partial match with limited evidence"
        else:
            notes = "No matching evidence found"
        
        if not evidence:
            evidence.append(EvidenceSnippet(
                text="No specific evidence found",
                source="None",
                depth_factor=0
            ))

        matches.append(RequirementMatch(
            requirement=req.description,
            evidence=evidence[:5],  # Allow more evidence snippets
            match_percentage=round(match_pct, 2),
            notes=notes
        ))

    return RequirementMatrix(matches=matches)
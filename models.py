from dataclasses import dataclass
from typing import List, Optional, Dict, Any

# Input Models
@dataclass
class EvaluationInput:
    job_description: str
    linkedin_summary: Optional[str] = None
    github_summary: Optional[str] = None
    certifications: Optional[List[str]] = None

# Note: Resume file will be handled separately as UploadFile in FastAPI


# JD Requirements Models
@dataclass
class Requirement:
    category: str  # MANDATORY, CORE, PREFERRED, NICE TO HAVE
    description: str
    weight: float

@dataclass
class JDStructure:
    requirements: List[Requirement]
    weight_model: Dict[str, float]
    job_title: Optional[str] = None
    work_location: Optional[str] = None
    requires_government_experience: bool = False
    jd_skills: List[str] = None  # Skills extracted from job description
    job_title_match: Optional[float] = None  # Confidence score for title matching

# Resume Parsing Models
@dataclass
class ResumeSection:
    skills: List[str]
    tools: List[str]
    projects: List[str]
    responsibilities: List[str]
    achievements: List[str]
    timeline: str
    certifications: List[str]
    communication_quality: str
    location: Optional[str] = None
    government_experience: bool = False
    years_experience: Optional[int] = None

@dataclass
class ParsedResume:
    sections: ResumeSection
    inconsistencies: List[str]

# Matching Models
@dataclass
class EvidenceSnippet:
    text: str
    source: str  # Resume, LinkedIn, GitHub, Certification
    depth_factor: int

@dataclass
class RequirementMatch:
    requirement: str
    evidence: List[EvidenceSnippet]
    match_percentage: float
    notes: str

@dataclass
class RequirementMatrix:
    matches: List[RequirementMatch]

# Scoring Models
@dataclass
class MatchScore:
    final_score: float
    breakdown: Dict[str, float]
    location_match: Optional[float] = None
    government_experience_match: Optional[float] = None

# Gate Models
@dataclass
class GateResult:
    gate_name: str
    passed: bool
    severity: str
    evidence: str

@dataclass
class ScreeningGates:
    gates: List[GateResult]
    overall_pass: bool

# Red Flag Models
@dataclass
class RedFlag:
    description: str
    phone_question: str
    severity: str

@dataclass
class RedFlags:
    flags: List[RedFlag]


# Interview Prep Models
@dataclass
class InterviewQuestion:
    question: str
    type: str  # Technical, Behavioral, Red-flag, Client, etc.
    benchmarks: List[str]
    red_flags: List[str]  # Answers that indicate rejection
    example_answer: str  # Good example answer

@dataclass
class InterviewPrep:
    questions: List[InterviewQuestion]



# Submission Readiness
@dataclass
class SubmissionReadiness:
    ready: bool
    reason: str
    corrective_actions: List[str]

# Follow-up Models
@dataclass
class FollowupInput:
    question: str
    evaluation_data: Dict[str, Any]

@dataclass
class FollowupResponse:
    answer: str

# Resume Rewriter Models
@dataclass
class RewrittenResume:
    content: str
    changes_made: List[str]

# Rate Alignment Models
@dataclass
class RateAnalysis:
    market_median: float
    candidate_expected: Optional[float]
    vendor_margin: float
    alignment_score: float
    label: str

# Dropout Risk Models
@dataclass
class DropoutRisk:
    score: int
    label: str
    factors: List[str]

# Research Models
@dataclass
class DomainLandscape:
    govtech_trends: List[str]
    compliance_frameworks: List[str]

@dataclass
class ClientDepartmentResearch:
    current_projects: List[str]
    modernization_goals: List[str]
    pain_points: List[str]
    technologies_used: List[str]
    standards: List[str]

@dataclass
class StateMarketIntelligence:
    skill_scarcity: str
    salary_range: str
    competitors: List[str]
    hiring_behavior: str

@dataclass
class DepartmentIntent:
    real_objective: str
    hidden_requirements: List[str]

@dataclass
class MarketIntelligence:
    domain_landscape: DomainLandscape
    department_research: ClientDepartmentResearch
    state_intelligence: StateMarketIntelligence
    intent_requirements: DepartmentIntent

# Main Output Model
@dataclass
class EvaluationOutput:
    final_match_score: float
    decision: str
    jd_structure: JDStructure
    parsed_resume: ParsedResume
    requirement_matrix: RequirementMatrix
    match_score: MatchScore
    screening_gates: ScreeningGates
    red_flags: RedFlags
    rewritten_resume: RewrittenResume
    interview_prep: InterviewPrep
    rate_alignment: RateAnalysis
    dropout_risk: DropoutRisk
    submission_readiness: SubmissionReadiness
    matched_skills: List[str]
    missing_skills: List[str]
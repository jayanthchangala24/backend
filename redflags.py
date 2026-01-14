from models import RedFlags, RedFlag, ParsedResume

def detect_red_flags(parsed_resume: ParsedResume) -> RedFlags:
    """Detect red flags in resume."""
    flags = []

    # Check for timeline gaps
    if "gap" in parsed_resume.sections.timeline.lower():
        flags.append(RedFlag(
            description="Timeline gap detected",
            phone_question="Can you explain the employment gap from X to Y?",
            severity="Medium"
        ))

    # Check for inconsistencies
    if parsed_resume.inconsistencies:
        flags.append(RedFlag(
            description="Inconsistencies between sources",
            phone_question="There seems to be a discrepancy in your experience description between LinkedIn and resume. Can you clarify?",
            severity="High"
        ))

    # Job hopping
    if len(parsed_resume.sections.responsibilities) > 5 and "short" in parsed_resume.sections.timeline.lower():
        flags.append(RedFlag(
            description="Frequent job changes",
            phone_question="You've had several short-term positions. What are your long-term career goals?",
            severity="Medium"
        ))

    return RedFlags(flags=flags)
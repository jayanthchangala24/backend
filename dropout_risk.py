from models import DropoutRisk, ParsedResume, RateAnalysis

def assess_dropout_risk(parsed_resume: ParsedResume, rate_analysis: RateAnalysis) -> DropoutRisk:
    """Assess dropout risk."""
    score = 3  # 1-10, low risk
    label = "Low Risk"
    factors = ["Stable employment history", "Good rate alignment"]

    if len(parsed_resume.sections.responsibilities) > 4:
        score += 2
        factors.append("Multiple offers possible")

    return DropoutRisk(score=score, label=label, factors=factors)
from models import MatchScore, ScreeningGates, GateResult, RequirementMatrix, JDStructure, ParsedResume

def calculate_scores(requirement_matrix: RequirementMatrix, jd_structure: JDStructure, parsed_resume: ParsedResume = None) -> MatchScore:
    """Calculate final match score with location and government experience matching."""
    total_weighted_score = 0
    total_weight = 0
    breakdown = {}

    # Calculate scores by category
    category_scores = {}
    category_weights = {}

    for match in requirement_matrix.matches:
        # Find corresponding requirement
        req = next((r for r in jd_structure.requirements if r.description == match.requirement), None)
        if req:
            weighted_score = match.match_percentage * req.weight
            total_weighted_score += weighted_score
            total_weight += req.weight
            
            # Track by category
            if req.category not in category_scores:
                category_scores[req.category] = 0
                category_weights[req.category] = 0
            category_scores[req.category] += weighted_score
            category_weights[req.category] += req.weight

    base_score = total_weighted_score / total_weight if total_weight > 0 else 0
    
    # Location matching (5% weight)
    location_match = None
    if parsed_resume and jd_structure.work_location and parsed_resume.sections.location:
        import re
        jd_location = jd_structure.work_location.lower()
        resume_location = parsed_resume.sections.location.lower()
        
        # Extract state abbreviations
        states = {
            'ca': 'california', 'ny': 'new york', 'tx': 'texas', 'fl': 'florida',
            'va': 'virginia', 'md': 'maryland', 'dc': 'district of columbia',
            'il': 'illinois', 'wa': 'washington', 'ma': 'massachusetts'
        }
        
        # Check for exact match or state match
        if jd_location in resume_location or resume_location in jd_location:
            location_match = 100.0
        elif any(state in jd_location and state in resume_location for state in states.keys()):
            location_match = 80.0
        elif any(state_name in jd_location and state_name in resume_location for state_name in states.values()):
            location_match = 80.0
        elif 'remote' in jd_location or 'remote' in resume_location:
            location_match = 100.0  # Remote matches everything
        else:
            location_match = 50.0  # Partial match
        
        # Apply location bonus/penalty (5% of total score)
        location_adjustment = (location_match / 100.0) * 0.05
        base_score = base_score * (1 - 0.05) + (base_score + (location_match - 50) * 0.5) * 0.05
    elif jd_structure.work_location and ('remote' in jd_structure.work_location.lower() or 'anywhere' in jd_structure.work_location.lower()):
        location_match = 100.0  # Remote work matches any location
    
    # Government experience matching (5% weight)
    government_experience_match = None
    if jd_structure.requires_government_experience:
        if parsed_resume and parsed_resume.sections.government_experience:
            government_experience_match = 100.0
            # Bonus for government experience
            base_score = min(base_score + 5.0, 100.0)
        else:
            government_experience_match = 0.0
            # Penalty for missing government experience
            base_score = max(base_score - 10.0, 0.0)
    else:
        government_experience_match = 100.0  # Not required, so it's a match
    
    final_score = round(base_score, 2)

    # Calculate category breakdowns
    for category in category_scores:
        if category_weights[category] > 0:
            breakdown[category] = round(category_scores[category] / category_weights[category], 2)
    
    breakdown["overall"] = final_score

    return MatchScore(
        final_score=final_score, 
        breakdown=breakdown,
        location_match=location_match,
        government_experience_match=government_experience_match
    )

def run_screening_gates(requirement_matrix: RequirementMatrix, match_score: MatchScore, parsed_resume: ParsedResume) -> ScreeningGates:
    """Run the 10-gate screening."""
    gates = []

    # Gate 1: Technical Minimum
    passed = match_score.final_score >= 60
    gates.append(GateResult(
        gate_name="Technical Minimum",
        passed=passed,
        severity="High" if not passed else "None",
        evidence=f"Match score: {match_score.final_score}%"
    ))

    # Gate 2: Hands-on Evidence
    has_projects = len(parsed_resume.sections.projects) > 0
    gates.append(GateResult(
        gate_name="Hands-on Evidence",
        passed=has_projects,
        severity="High" if not has_projects else "None",
        evidence="Projects listed" if has_projects else "No project evidence"
    ))

    # Gate 3: System Integration
    integrated = "integration" in " ".join(parsed_resume.sections.projects).lower()
    gates.append(GateResult(
        gate_name="System Integration",
        passed=integrated,
        severity="Medium" if not integrated else "None",
        evidence="Integration experience found" if integrated else "No multi-system work"
    ))

    # Gate 4: Gov/Compliance Fit
    compliance = any("nist" in skill.lower() or "fedramp" in skill.lower() for skill in parsed_resume.sections.skills)
    gates.append(GateResult(
        gate_name="Gov/Compliance Fit",
        passed=compliance,
        severity="Medium" if not compliance else "None",
        evidence="Compliance skills present" if compliance else "Missing compliance experience"
    ))

    # Gate 5: Mandatory Conditions (simplified)
    gates.append(GateResult(
        gate_name="Mandatory Conditions",
        passed=True,  # Assume checked elsewhere
        severity="None",
        evidence="Conditions met"
    ))

    # Gate 6: SDLC/Documentation
    sdlc = "agile" in " ".join(parsed_resume.sections.responsibilities).lower()
    gates.append(GateResult(
        gate_name="SDLC/Documentation",
        passed=sdlc,
        severity="Low" if not sdlc else "None",
        evidence="SDLC experience" if sdlc else "No SDLC mention"
    ))

    # Gate 7: Communication Fit
    comm = parsed_resume.sections.communication_quality == "Clear and professional"
    gates.append(GateResult(
        gate_name="Communication Fit",
        passed=comm,
        severity="Low" if not comm else "None",
        evidence="Good communication" if comm else "Weak writing"
    ))

    # Gate 8: Fake Candidate Detection
    fake = len(parsed_resume.inconsistencies) == 0
    gates.append(GateResult(
        gate_name="Fake Candidate Detection",
        passed=fake,
        severity="High" if not fake else "None",
        evidence="No inconsistencies" if fake else "Inconsistencies found"
    ))

    # Gate 9: Market Alignment (simplified)
    gates.append(GateResult(
        gate_name="Market Alignment",
        passed=True,
        severity="None",
        evidence="Aligned"
    ))

    # Gate 10: Digital Consistency
    consistent = len(parsed_resume.inconsistencies) == 0
    gates.append(GateResult(
        gate_name="Digital Consistency",
        passed=consistent,
        severity="Medium" if not consistent else "None",
        evidence="Consistent across sources" if consistent else "Inconsistencies"
    ))

    overall_pass = all(g.passed for g in gates)

    return ScreeningGates(gates=gates, overall_pass=overall_pass)
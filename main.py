from flask import Flask, request, jsonify
from flask_cors import CORS
from dataclasses import asdict
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from parsers import parse_jd, parse_resume, extract_text_from_file, _calculate_title_similarity
from matching import match_requirements
from scoring import calculate_scores, run_screening_gates
from redflags import detect_red_flags
from interview_prep import generate_interview_prep
from followup import answer_followup
from skills_extractor import extract_skills_simple

app = Flask(__name__)
CORS(app)  # Enable CORS for frontend

@app.route('/')
def home():
    return {'status': 'Recruitment Engine API is running'}

@app.route('/evaluate', methods=['POST'])
def evaluate_candidate():
    print("Starting evaluation...")
    try:
        job_description = request.form.get('job_description')
        resume_file = request.files.get('resume')
        linkedin_summary = request.form.get('linkedin_summary')
        github_summary = request.form.get('github_summary')
        certifications_str = request.form.get('certifications', '')
        certifications = [c.strip() for c in certifications_str.split(',') if c.strip()]

        if not job_description or not resume_file:
            return jsonify({'error': 'Job description and resume are required'}), 400

        # Validate file type: only .pdf, .docx, .doc allowed
        allowed_extensions = ['.pdf', '.docx', '.doc']
        filename = resume_file.filename.lower()
        if not any(filename.endswith(ext) for ext in allowed_extensions):
            return jsonify({'error': 'Invalid file type. Only PDF, DOCX, and DOC files are allowed.'}), 400

        # Extract resume text
        resume_content = resume_file.read()
        resume_text = extract_text_from_file(resume_content, resume_file.filename)

        # Step 1: JD Structure
        jd_structure = parse_jd(job_description)

        # Step 2: Parse Resume
        parsed_resume = parse_resume(resume_text, linkedin_summary, github_summary, certifications)

        # Step 3: Matching
        requirement_matrix = match_requirements(jd_structure, parsed_resume)

        # Step 4: Scoring (with location and government experience matching)
        match_score = calculate_scores(requirement_matrix, jd_structure, parsed_resume)

        # Step 5: Gates
        screening_gates = run_screening_gates(requirement_matrix, match_score, parsed_resume)

        # Step 6: Red Flags
        red_flags = detect_red_flags(parsed_resume)

        # Step 7: Interview Prep
        interview_prep = generate_interview_prep(requirement_matrix, red_flags, job_description, resume_text)

        # Use skills from jd_structure (extracted using taxonomy-based extraction)
        jd_skills = jd_structure.jd_skills if jd_structure.jd_skills else []
        
        # Also use taxonomy-based extraction on JD to get all skills
        try:
            from skills_extractor import extract_skills_simple
            jd_taxonomy_skills = extract_skills_simple(job_description)
            # Merge with existing skills
            jd_skills = list(set(jd_skills + jd_taxonomy_skills))
        except Exception as e:
            print(f"Skills extractor error for JD: {e}")
        
        jd_required_skills = set(jd_skills)
        
        # Also check for skills mentioned in JD requirements
        skill_patterns = {
            "Python": ["python", "py", "django", "flask", "pandas", "numpy"],
            "Java": ["java", "spring", "j2ee", "jsp"],
            "JavaScript": ["javascript", "js", "ecmascript", "typescript", "ts"],
            "TypeScript": ["typescript", "ts"],
            "AWS": ["aws", "amazon web services", "s3", "ec2", "lambda"],
            "Azure": ["azure", "microsoft azure"],
            "GCP": ["gcp", "google cloud", "google cloud platform"],
            "SQL": ["sql", "mysql", "postgresql", "oracle", "sql server", "database"],
            "React": ["react", "reactjs", "react.js"],
            "Node.js": ["node", "nodejs", "node.js", "express"],
            "Docker": ["docker", "container"],
            "Kubernetes": ["kubernetes", "k8s", "kube"],
            "Git": ["git", "github", "gitlab"],
            "CI/CD": ["ci/cd", "jenkins", "gitlab ci", "github actions"],
            "Agile": ["agile", "scrum", "sprint"],
            "DevOps": ["devops", "sre"],
            "Linux": ["linux", "unix", "bash"],
            "Microservices": ["microservices", "microservice", "api", "rest"],
            "Machine Learning": ["machine learning", "ml", "tensorflow", "pytorch"],
            "Data Science": ["data science", "data analysis"],
            "Security": ["security", "cybersecurity", "nist", "fedramp", "hipaa"],
            "Testing": ["testing", "test", "qa", "selenium", "junit"]
        }
        
        for req in jd_structure.requirements:
            req_lower = req.description.lower()
            for skill, patterns in skill_patterns.items():
                if any(pattern in req_lower for pattern in patterns):
                    jd_required_skills.add(skill)

        # Resume skills (already extracted from parsers using taxonomy)
        resume_skill_set = set(parsed_resume.sections.skills)
        
        # Also add taxonomy-extracted skills from resume
        try:
            resume_taxonomy_skills = extract_skills_simple(resume_text)
            resume_skill_set = resume_skill_set | set(resume_taxonomy_skills)
        except Exception as e:
            print(f"Skills extractor error for resume: {e}")
        
        # Match skills: intersection of JD required skills and resume skills
        matched_skills = list(jd_required_skills & resume_skill_set)
        missing_skills = list(jd_required_skills - resume_skill_set)
        
        # Add additional resume skills that might be relevant (bonus matches)
        additional_resume_skills = list(resume_skill_set - jd_required_skills)

        # Job title semantic matching
        # Extract resume roles from Gemini data or parsed resume
        resume_roles = []
        if hasattr(parsed_resume, 'sections') and hasattr(parsed_resume.sections, 'responsibilities'):
            # Try to extract roles from responsibilities or use Gemini extracted data
            pass
        
        # Get job title from JD
        jd_job_title = jd_structure.job_title if jd_structure.job_title else ""
        
        # Calculate title match confidence using similarity
        # Compare JD title with resume roles (extracted by Gemini)
        title_match_confidence = 0.0
        if jd_job_title and parsed_resume.sections.responsibilities:
            # Try to extract role from resume text using common patterns
            import re
            role_patterns = [
                r'(?:worked as|role of|served as|position of)\s+([A-Z][A-Za-z\s]+(?:Engineer|Developer|Analyst|Manager|Specialist|Architect))',
                r'^([A-Z][A-Za-z\s]+(?:Engineer|Developer|Analyst|Manager|Specialist|Architect))',
            ]
            for pattern in role_patterns:
                role_match = re.search(pattern, resume_text, re.IGNORECASE | re.MULTILINE)
                if role_match:
                    resume_role = role_match.group(1).strip()
                    title_match_confidence = _calculate_title_similarity(jd_job_title, resume_role)
                    if title_match_confidence > 0:
                        break
        
        # If no role found, use a default moderate match
        if title_match_confidence == 0.0 and jd_job_title:
            title_match_confidence = 0.5  # Neutral match if role can't be determined

        # Calculate final score with all criteria
        # Base score from matching (80% weight)
        base_score_raw = match_score.final_score
        base_score_weighted = base_score_raw * 0.80

        # Government experience (10% weight)
        gov_match_raw = match_score.government_experience_match if match_score.government_experience_match is not None else 100.0
        gov_score_weighted = gov_match_raw * 0.10

        # Skills match (10% weight)
        skill_match_ratio = len(matched_skills) / max(len(jd_required_skills), 1) if jd_required_skills else 1.0
        skills_match_raw = skill_match_ratio * 100.0
        skills_score_weighted = skills_match_raw * 0.10

        # Final weighted score
        final_weighted_score = base_score_weighted + gov_score_weighted + skills_score_weighted
        final_weighted_score = min(final_weighted_score, 100.0)
        final_weighted_score = round(final_weighted_score, 2)
        
        # Build detailed scoring matrices
        # Individual requirement scores
        requirement_scores = []
        for match in requirement_matrix.matches:
            req = next((r for r in jd_structure.requirements if r.description == match.requirement), None)
            if req:
                requirement_scores.append({
                    'requirement': match.requirement,
                    'category': req.category,
                    'weight': req.weight,
                    'match_percentage': match.match_percentage,
                    'weighted_score': match.match_percentage * req.weight,
                    'notes': match.notes,
                    'evidence_count': len(match.evidence)
                })

        # Category-wise scores
        category_scores_detail = {}
        for category in ['MANDATORY', 'CORE', 'PREFERRED', 'NICE TO HAVE']:
            cat_matches = [r for r in requirement_scores if r['category'] == category]
            if cat_matches:
                total_weight = sum(r['weight'] for r in cat_matches)
                total_weighted_score = sum(r['weighted_score'] for r in cat_matches)
                avg_score = (total_weighted_score / total_weight) if total_weight > 0 else 0
                category_scores_detail[category] = {
                    'average_score': round(avg_score, 2),
                    'total_weight': round(total_weight, 4),
                    'total_weighted_score': round(total_weighted_score, 2),
                    'requirement_count': len(cat_matches),
                    'requirements': [
                        {
                            'requirement': r['requirement'],
                            'match_percentage': r['match_percentage'],
                            'weighted_score': round(r['weighted_score'], 2)
                        } for r in cat_matches
                    ]
                }

        # Comprehensive scoring breakdown
        scoring_breakdown = {
            'final_score': {
                'value': final_weighted_score,
                'components': {
                    'base_match': {
                        'raw_score': round(base_score_raw, 2),
                        'weight': 0.80,
                        'weighted_score': round(base_score_weighted, 2),
                        'description': 'Base matching score from requirement analysis'
                    },
                    'government_experience': {
                        'raw_score': round(gov_match_raw, 2),
                        'weight': 0.10,
                        'weighted_score': round(gov_score_weighted, 2),
                        'description': 'Government experience match score',
                        'required': jd_structure.requires_government_experience,
                        'has_experience': parsed_resume.sections.government_experience
                    },
                    'skills_match': {
                        'raw_score': round(skills_match_raw, 2),
                        'weight': 0.10,
                        'weighted_score': round(skills_score_weighted, 2),
                        'description': 'Skills compatibility score',
                        'matched_skills_count': len(matched_skills),
                        'missing_skills_count': len(missing_skills),
                        'total_required_skills': len(jd_required_skills),
                        'match_ratio': round(skill_match_ratio, 4)
                    }
                },
                'calculation': f"{round(base_score_weighted, 2)} + {round(gov_score_weighted, 2)} + {round(skills_score_weighted, 2)} = {final_weighted_score}"
            },
            'category_scores': category_scores_detail,
            'requirement_scores': requirement_scores,
            'match_score_breakdown': match_score.breakdown
        }
        
        # Summary for quick reference
        summary = {
            'final_score': final_weighted_score,
            'decision': "Submit" if final_weighted_score >= 75 else "Reject",
            'score_components': {
                'base_match': round(base_score_raw, 2),
                'government_experience': round(gov_match_raw, 2),
                'skills_match': round(skills_match_raw, 2)
            },
            'key_metrics': {
                'matched_skills_count': len(matched_skills),
                'missing_skills_count': len(missing_skills),
                'total_requirements': len(jd_structure.requirements),
                'matched_requirements': len([m for m in requirement_matrix.matches if m.match_percentage >= 50]),
                'government_experience_match': gov_match_raw >= 80 if gov_match_raw else None
            }
        }
        
        # Compile output
        output = {
            'summary': summary,
            'final_match_score': final_weighted_score,
            'decision': "Submit" if final_weighted_score >= 75 else "Reject",
            'scoring_breakdown': scoring_breakdown,
            'base_match_score': base_score_raw,
            'government_experience_match': gov_match_raw,
            'skills_match_score': skills_match_raw,
            'job_title': jd_structure.job_title,
            'job_title_match': title_match_confidence,
            'requires_government_experience': jd_structure.requires_government_experience,
            'has_government_experience': parsed_resume.sections.government_experience,
            'jd_skills': list(jd_required_skills),
            'resume_skills': list(resume_skill_set),
            'matched_skills': matched_skills,
            'missing_skills': missing_skills,
            'all_resume_skills': list(resume_skill_set),  # All skills from resume
            # Include original documents for follow-up Q&A
            'original_resume_text': resume_text,
            'original_jd_text': job_description,
            'jd_structure': asdict(jd_structure),
            'parsed_resume': asdict(parsed_resume),
            'requirement_matrix': asdict(requirement_matrix),
            'match_score': asdict(match_score),
            'screening_gates': asdict(screening_gates),
            'red_flags': asdict(red_flags),
            'interview_prep': asdict(interview_prep)
        }

        return jsonify(output)

    except Exception as e:
        # Log error securely without exposing to client
        import logging
        logging.error(f"Evaluation error: {str(e)}", exc_info=True)
        return jsonify({'error': 'An internal server error occurred. Please try again later.'}), 500

@app.route('/followup', methods=['POST'])
def followup_question():
    try:
        data = request.get_json()
        question = data.get('question')
        evaluation_data = data.get('evaluation_data')

        if not question or not evaluation_data:
            return jsonify({'error': 'Question and evaluation data are required'}), 400

        answer = answer_followup(question, evaluation_data)
        return jsonify({'answer': answer})

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/bulk_evaluate', methods=['POST'])
def bulk_evaluate_candidates():
    try:
        job_description = request.form.get('job_description')
        resumes = request.files.getlist('resumes')

        if not job_description or not resumes:
            return jsonify({'error': 'Job description and resumes are required'}), 400

        evaluations = []

        for resume_file in resumes:
            # Validate file type
            allowed_extensions = ['.pdf', '.docx', '.doc']
            filename = resume_file.filename.lower()
            if not any(filename.endswith(ext) for ext in allowed_extensions):
                continue  # Skip invalid files

            # Extract text
            resume_content = resume_file.read()
            resume_text = extract_text_from_file(resume_content, resume_file.filename)

            # Process as single evaluation
            jd_structure = parse_jd(job_description)
            parsed_resume = parse_resume(resume_text, '', '', [])  # No linkedin/github for bulk
            requirement_matrix = match_requirements(jd_structure, parsed_resume)
            match_score = calculate_scores(requirement_matrix, jd_structure, parsed_resume)
            screening_gates = run_screening_gates(requirement_matrix, match_score, parsed_resume)
            red_flags = detect_red_flags(parsed_resume)
            interview_prep = generate_interview_prep(requirement_matrix, red_flags, job_description, resume_text)

            # Calculate skills etc. (copy from single)
            skill_patterns = {
                "Python": ["python", "py", "django", "flask", "pandas", "numpy"],
                "Java": ["java", "spring", "j2ee", "jsp"],
                "JavaScript": ["javascript", "js", "ecmascript", "typescript", "ts"],
                "TypeScript": ["typescript", "ts"],
                "AWS": ["aws", "amazon web services", "s3", "ec2", "lambda"],
                "Azure": ["azure", "microsoft azure"],
                "GCP": ["gcp", "google cloud", "google cloud platform"],
                "SQL": ["sql", "mysql", "postgresql", "oracle", "sql server", "database"],
                "React": ["react", "reactjs", "react.js"],
                "Node.js": ["node", "nodejs", "node.js", "express"],
                "Docker": ["docker", "container"],
                "Kubernetes": ["kubernetes", "k8s", "kube"],
                "Git": ["git", "github", "gitlab"],
                "CI/CD": ["ci/cd", "jenkins", "gitlab ci", "github actions"],
                "Agile": ["agile", "scrum", "sprint"],
                "DevOps": ["devops", "sre"],
                "Linux": ["linux", "unix", "bash"],
                "Microservices": ["microservices", "microservice", "api", "rest"],
                "Machine Learning": ["machine learning", "ml", "tensorflow", "pytorch"],
                "Data Science": ["data science", "data analysis"],
                "Security": ["security", "cybersecurity", "nist", "fedramp", "hipaa"],
                "Testing": ["testing", "test", "qa", "selenium", "junit"]
            }

            jd_required_skills = set()
            jd_lower = job_description.lower()
            for skill, patterns in skill_patterns.items():
                if any(pattern in jd_lower for pattern in patterns):
                    jd_required_skills.add(skill)

            resume_skill_set = set(parsed_resume.sections.skills)
            
            # Also add taxonomy-extracted skills from resume
            try:
                resume_taxonomy_skills = extract_skills_simple(resume_text)
                resume_skill_set = resume_skill_set | set(resume_taxonomy_skills)
            except Exception as e:
                print(f"Skills extractor error for resume: {e}")

            for req in jd_structure.requirements:
                req_lower = req.description.lower()
                for skill, patterns in skill_patterns.items():
                    if any(pattern in req_lower for pattern in patterns):
                        jd_required_skills.add(skill)

            matched_skills = list(jd_required_skills & resume_skill_set)
            missing_skills = list(jd_required_skills - resume_skill_set)

            # Calculate final score (copy logic)
            base_score_raw = match_score.final_score
            base_score_weighted = base_score_raw * 0.80
            gov_match_raw = match_score.government_experience_match if match_score.government_experience_match is not None else 100.0
            gov_score_weighted = gov_match_raw * 0.10
            skill_match_ratio = len(matched_skills) / max(len(jd_required_skills), 1) if jd_required_skills else 1.0
            skills_match_raw = skill_match_ratio * 100.0
            skills_score_weighted = skills_match_raw * 0.10
            final_weighted_score = base_score_weighted + gov_score_weighted + skills_score_weighted
            final_weighted_score = min(final_weighted_score, 100.0)
            final_weighted_score = round(final_weighted_score, 2)

            # Build detailed scoring matrices
            requirement_scores = []
            for match in requirement_matrix.matches:
                req = next((r for r in jd_structure.requirements if r.description == match.requirement), None)
                if req:
                    requirement_scores.append({
                        'requirement': match.requirement,
                        'category': req.category,
                        'weight': req.weight,
                        'match_percentage': match.match_percentage,
                        'weighted_score': match.match_percentage * req.weight,
                        'evidence_count': len(match.evidence)
                    })

            category_scores_detail = {}
            for category in ['MANDATORY', 'CORE', 'PREFERRED', 'NICE TO HAVE']:
                cat_matches = [r for r in requirement_scores if r['category'] == category]
                if cat_matches:
                    total_weight = sum(r['weight'] for r in cat_matches)
                    total_weighted_score = sum(r['weighted_score'] for r in cat_matches)
                    avg_score = (total_weighted_score / total_weight) if total_weight > 0 else 0
                    category_scores_detail[category] = {
                        'average_score': round(avg_score, 2),
                        'total_weight': round(total_weight, 4),
                        'total_weighted_score': round(total_weighted_score, 2),
                        'requirement_count': len(cat_matches),
                        'requirements': [
                            {
                                'requirement': r['requirement'],
                                'match_percentage': r['match_percentage'],
                                'weighted_score': round(r['weighted_score'], 2)
                            } for r in cat_matches
                        ]
                    }

            scoring_breakdown = {
                'final_score': {
                    'value': final_weighted_score,
                    'components': {
                        'base_match': {
                            'raw_score': round(base_score_raw, 2),
                            'weight': 0.80,
                            'weighted_score': round(base_score_weighted, 2),
                            'description': 'Base matching score from requirement analysis'
                        },
                        'government_experience': {
                            'raw_score': round(gov_match_raw, 2),
                            'weight': 0.10,
                            'weighted_score': round(gov_score_weighted, 2),
                            'description': 'Government experience match score'
                        },
                        'skills_match': {
                            'raw_score': round(skills_match_raw, 2),
                            'weight': 0.10,
                            'weighted_score': round(skills_score_weighted, 2),
                            'description': 'Skills compatibility score'
                        }
                    },
                    'calculation': f"{round(base_score_weighted, 2)} + {round(gov_score_weighted, 2)} + {round(skills_score_weighted, 2)} = {final_weighted_score}"
                },
                'category_scores': category_scores_detail,
                'requirement_scores': requirement_scores
            }

            # Build evaluation dict (similar to single)
            evaluation = {
                'filename': resume_file.filename,
                'final_match_score': final_weighted_score,
                'decision': "Submit" if final_weighted_score >= 75 else "Reject",
                'scoring_breakdown': scoring_breakdown,
                'matched_skills': matched_skills,
                'missing_skills': missing_skills,
                'all_resume_skills': list(resume_skill_set),
                'jd_required_skills': list(jd_required_skills),
                'resume_skills': list(resume_skill_set),
                'jd_structure': asdict(jd_structure),
                'parsed_resume': asdict(parsed_resume),
                'requirement_matrix': asdict(requirement_matrix),
                'screening_gates': asdict(screening_gates),
                'red_flags': asdict(red_flags),
                'interview_prep': asdict(interview_prep),
            }
            evaluations.append(evaluation)

        # Sort by score descending
        evaluations.sort(key=lambda x: x['final_match_score'], reverse=True)

        # Top 3
        top_3 = evaluations[:3]

        return jsonify({
            'evaluations': evaluations,
            'top_3': [{'filename': e['filename'], 'score': e['final_match_score']} for e in top_3]
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == "__main__":
    app.run(host="localhost", port=8000, debug=True)
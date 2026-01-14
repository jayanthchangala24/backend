import google.generativeai as genai
import os
from models import FollowupResponse

genai.configure(api_key=os.getenv("GEMINI_API_KEY", "your-api-key-here"))

def answer_followup(question: str, evaluation_data: dict) -> str:
    """Answer follow-up questions using comprehensive evaluation data and Gemini AI."""
    # Check for simple conversational questions first
    question_lower = question.lower().strip()

    # Handle greetings and simple conversational queries
    if question_lower in ['hi', 'hello', 'hey', 'greetings', 'good morning', 'good afternoon', 'good evening']:
        return "Hello! I'm here to help you with questions about this candidate evaluation. You can ask me anything about the resume, job description, match analysis, or any other aspect of this recruitment assessment. How can I assist you today?"

    if any(word in question_lower for word in ['thank', 'thanks']):
        return "You're welcome! I'm glad I could help with your recruitment questions. Feel free to ask if you need more details about this candidate evaluation."

    if question_lower in ['bye', 'goodbye', 'see you', 'farewell']:
        return "Goodbye! If you have more questions about this candidate or need to evaluate another resume, I'll be here to help."

    if any(word in question_lower for word in ['how are you', 'how do you do', 'what\'s up']):
        return "I'm doing well, thank you for asking! I'm here and ready to help you analyze this candidate evaluation. What would you like to know?"

    # Get comprehensive data for detailed analysis
    resume_text = evaluation_data.get('original_resume_text', '')
    jd_text = evaluation_data.get('original_jd_text', '')

    # Build comprehensive context from all evaluation data
    context_parts = []

    # Basic evaluation info
    context_parts.append(f"""
EVALUATION OVERVIEW:
- Final Match Score: {evaluation_data.get('final_match_score', 'N/A')}%
- Recommendation: {evaluation_data.get('decision', 'Unknown')}
- Job Title: {evaluation_data.get('job_title', 'Unknown')}
- Work Location: {evaluation_data.get('jd_structure', {}).get('work_location', 'Unknown')}
""")

    # Skills analysis
    matched_skills = evaluation_data.get('matched_skills', [])
    missing_skills = evaluation_data.get('missing_skills', [])
    context_parts.append(f"""
SKILLS ANALYSIS:
- Matched Skills ({len(matched_skills)}): {', '.join(matched_skills[:10])}
- Missing Skills ({len(missing_skills)}): {', '.join(missing_skills[:10])}
- Resume Skills: {', '.join(evaluation_data.get('resume_skills', [])[:10])}
""")

    # Experience and background
    parsed_resume = evaluation_data.get('parsed_resume', {})
    sections = parsed_resume.get('sections', {})
    context_parts.append(f"""
CANDIDATE BACKGROUND:
- Years of Experience: {sections.get('years_experience', 'Unknown')}
- Government Experience: {'Yes' if sections.get('government_experience') else 'No'}
- Location: {sections.get('location', 'Unknown')}
- Communication Quality: {sections.get('communication_quality', 'Unknown')}
""")

    # Scoring breakdown
    scoring_breakdown = evaluation_data.get('scoring_breakdown', {})
    final_score_comp = scoring_breakdown.get('final_score', {}).get('components', {})
    context_parts.append(f"""
SCORING BREAKDOWN:
- Base Match Score: {final_score_comp.get('base_match', {}).get('raw_score', 'N/A')}%
- Government Experience Match: {final_score_comp.get('government_experience', {}).get('raw_score', 'N/A')}%
- Skills Match Score: {final_score_comp.get('skills_match', {}).get('raw_score', 'N/A')}%
""")

    # Red flags
    red_flags = evaluation_data.get('red_flags', {}).get('flags', [])
    if red_flags:
        context_parts.append(f"""
RED FLAGS ({len(red_flags)} identified):
{chr(10).join([f"- {flag.get('description', 'Unknown')} (Severity: {flag.get('severity', 'Unknown')})" for flag in red_flags[:5]])}
""")


    # Interview preparation
    interview_prep = evaluation_data.get('interview_prep', {})
    if interview_prep.get('questions'):
        context_parts.append(f"""
INTERVIEW PREPARATION:
Available interview questions: {len(interview_prep['questions'])}
Sample questions: {', '.join([q.get('question', '')[:50] + '...' for q in interview_prep['questions'][:3]])}
""")

    # Combine all context
    full_context = '\n'.join(context_parts)

    # Create comprehensive prompt for Gemini
    prompt = f"""
You are an expert recruitment consultant and AI assistant. Answer this question about the candidate evaluation comprehensively and conversationally.

Use ALL the evaluation data provided to give accurate, detailed answers. Be helpful, professional, and reference specific details from the resume, job description, and analysis.

If the question is about general recruitment advice or evaluation methodology, provide expert insights.
If the question is about specific candidate details, reference concrete information from their resume and the job requirements.
If the question is analytical, explain your reasoning based on the evaluation data.

Question: {question}

COMPLETE EVALUATION CONTEXT:
{full_context}

ORIGINAL JOB DESCRIPTION:
{jd_text[:2000] if jd_text else "Not available"}

ORIGINAL RESUME TEXT:
{resume_text[:2000] if resume_text else "Not available"}

Provide a natural, conversational response that directly addresses the question using the evaluation data. Be specific, accurate, and helpful.
"""

    api_key = os.getenv("GEMINI_API_KEY", "your-api-key-here")
    if api_key == "your-api-key-here":
        # Enhanced mock response that handles more question types conversationally
        try:
            question_lower = question.lower()
            final_score = evaluation_data.get('final_match_score', 85)
            decision = evaluation_data.get('decision', 'Submit')
            matched_skills = evaluation_data.get('matched_skills', [])
            missing_skills = evaluation_data.get('missing_skills', [])
            red_flags = evaluation_data.get('red_flags', {}).get('flags', [])
            job_title = evaluation_data.get('job_title', 'Unknown Position')
            work_location = evaluation_data.get('jd_structure', {}).get('work_location', 'Unknown')

            # Handle conversational and general questions
            if any(word in question_lower for word in ['what can you', 'help me', 'what do you', 'capabilities']):
                return "I can help you analyze this candidate evaluation! I can answer questions about the candidate's skills, experience, match score, red flags, interview preparation, market intelligence, and any other aspects of this recruitment assessment. Just ask me anything about the resume, job description, or evaluation results."

            if 'summary' in question_lower or 'overview' in question_lower:
                response = f"This candidate is being evaluated for a {job_title} position"
                if work_location and work_location != 'Not Specified':
                    response += f" in {work_location}"
                response += f". They achieved a match score of {final_score}% and are {decision.lower()}ed for submission. "
                if matched_skills:
                    response += f"They have {len(matched_skills)} matching skills. "
                if missing_skills:
                    response += f"They are missing {len(missing_skills)} key skills. "
                if red_flags:
                    response += f"There are {len(red_flags)} red flags to consider."
                return response

            # Handle specific analytical questions
            if 'score' in question_lower or 'why' in question_lower:
                if 'low' in question_lower or final_score < 75:
                    response = f"The candidate's score of {final_score}% is below the submission threshold of 75%. "
                    if missing_skills:
                        response += f"Key missing skills include: {', '.join(missing_skills[:3])}. "
                    if red_flags:
                        response += f"There are also {len(red_flags)} red flags identified. "
                    response += "This suggests the candidate may need additional training or experience before being a strong fit."
                else:
                    response = f"The candidate achieved a strong score of {final_score}%, meeting the submission criteria. "
                    if matched_skills:
                        response += f"They demonstrate proficiency in {len(matched_skills)} required skills including: {', '.join(matched_skills[:3])}. "
                    response += "This indicates they're well-qualified for the position."

            elif 'skill' in question_lower or 'missing' in question_lower:
                if 'missing' in question_lower and missing_skills:
                    response = f"The candidate is missing these key skills: {', '.join(missing_skills)}. "
                    if matched_skills:
                        response += f"However, they do have strong proficiency in: {', '.join(matched_skills[:3])}. "
                    response += "Consider whether these gaps can be addressed through training or if they're critical for the role."
                elif matched_skills:
                    response = f"The candidate has excellent coverage of required skills, including: {', '.join(matched_skills[:5])}. "
                    if missing_skills:
                        response += f"They're only missing: {', '.join(missing_skills[:3])}. "
                else:
                    response = "The candidate's skills alignment appears strong with good coverage of job requirements."

            elif 'red flag' in question_lower or 'concern' in question_lower or 'issue' in question_lower:
                if red_flags:
                    response = f"There are {len(red_flags)} potential concerns identified: "
                    for flag in red_flags[:2]:
                        response += f"• {flag.get('description', 'Unknown issue')} (Severity: {flag.get('severity', 'Unknown')}). "
                    if len(red_flags) > 2:
                        response += f"Plus {len(red_flags) - 2} additional items. "
                    response += "These should be addressed in the interview process."
                else:
                    response = "No significant red flags were identified in this evaluation. The candidate appears to have a clean background for this position."

            elif 'experience' in question_lower or 'year' in question_lower or 'background' in question_lower:
                years_exp = evaluation_data.get('parsed_resume', {}).get('sections', {}).get('years_experience')
                gov_exp = evaluation_data.get('parsed_resume', {}).get('sections', {}).get('government_experience')
                response = f"The candidate has {years_exp or 'several'} years of professional experience"
                if gov_exp:
                    response += " with relevant government sector experience, which is valuable for this role."
                else:
                    response += ". While they don't have direct government experience, their background appears transferable."
                # Add more context about their experience
                responsibilities = evaluation_data.get('parsed_resume', {}).get('sections', {}).get('responsibilities', [])
                if responsibilities:
                    response += f" Their experience includes: {responsibilities[0][:100]}..."

            elif 'location' in question_lower or 'remote' in question_lower or 'onsite' in question_lower:
                work_loc = evaluation_data.get('jd_structure', {}).get('work_location', 'Not specified')
                candidate_loc = evaluation_data.get('parsed_resume', {}).get('sections', {}).get('location', 'Not specified')
                response = f"The position is located in {work_loc}. The candidate's location is {candidate_loc}. "
                if work_loc and candidate_loc:
                    if work_loc.lower() in candidate_loc.lower() or candidate_loc.lower() in work_loc.lower():
                        response += "This appears to be a good location match."
                    else:
                        response += "There may be relocation considerations to discuss."

            elif 'interview' in question_lower or 'question' in question_lower:
                interview_questions = evaluation_data.get('interview_prep', {}).get('questions', [])
                if interview_questions:
                    response = f"There are {len(interview_questions)} prepared interview questions available. "
                    response += f"Sample questions include: \"{interview_questions[0].get('question', '')[:80]}...\" "
                    response += "These questions are designed to assess the candidate's fit for this specific role."
                else:
                    response = "Interview preparation materials are available in the detailed analysis section."


            elif 'recommend' in question_lower or 'decision' in question_lower or 'submit' in question_lower or 'interview' in question_lower:
                response = f"Based on the evaluation, this candidate is {decision.lower()}ed for submission with a score of {final_score}%. "
                if final_score >= 75:
                    response += "They meet the criteria for moving forward in the recruitment process and would be a good candidate to interview."
                else:
                    response += "They fall below the standard threshold and may need additional consideration before interviewing."
                # Add specific interview recommendation
                if 'interview' in question_lower:
                    if final_score >= 85:
                        response += " Definitely recommend scheduling an interview - they appear to be a strong fit."
                    elif final_score >= 75:
                        response += " Yes, interviewing them would be worthwhile to assess fit in more detail."
                    else:
                        response += " It might be worth a brief screening call, but they may not be the strongest candidate."

            else:
                # Generic conversational response for unrecognized questions
                response = f"I'd be happy to help with that question about this candidate evaluation! The candidate is being considered for a {job_title} position and has a match score of {final_score}%. "
                if matched_skills:
                    response += f"They demonstrate {len(matched_skills)} key skills that align with the job requirements. "
                if missing_skills:
                    response += f"There are {len(missing_skills)} skills gaps to consider. "
                response += "What specific aspect would you like me to elaborate on?"

            return response.strip()

        except Exception as e:
            print(f"Enhanced mock response error: {e}")
            return f"I'm here to help with questions about this candidate evaluation! The candidate has a match score of {evaluation_data.get('final_match_score', 'unknown')}% and is {evaluation_data.get('decision', 'submit').lower()}ed for submission. What would you like to know?"
    else:
        try:
            import google.generativeai as genai
            genai.configure(api_key=api_key)
            model = genai.GenerativeModel('gemini-1.5-pro')
            response = model.generate_content(prompt, generation_config=genai.types.GenerationConfig(
                temperature=0.3,  # Lower temperature for more consistent, factual responses
                max_output_tokens=800,  # Allow longer responses for detailed answers
            ))
            return response.text.strip()
        except Exception as e:
            # Fallback to enhanced mock response if API fails
            print(f"Gemini API error: {e}")
            try:
                final_score = evaluation_data.get('final_match_score', 85)
                decision = evaluation_data.get('decision', 'Submit')
                job_title = evaluation_data.get('job_title', 'the position')
                return f"I apologize, but I'm having trouble connecting to my analysis service right now. Based on the evaluation data I have, this candidate is being considered for {job_title} and has a match score of {final_score}%. They are recommended for submission. Feel free to ask me specific questions about their skills, experience, or other evaluation details!"
            except:
                return "I'm here to help answer questions about this candidate evaluation! While I'm having technical difficulties connecting to my analysis service, I can still provide information about their match score, skills, experience, and other evaluation details. Feel free to ask me anything about this candidate!"
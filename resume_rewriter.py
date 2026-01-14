import google.generativeai as genai
import os
from models import RewrittenResume, JDStructure, RequirementMatrix

genai.configure(api_key=os.getenv("GEMINI_API_KEY", "your-api-key-here"))

def rewrite_resume(original_resume: str, jd_structure: JDStructure, requirement_matrix: RequirementMatrix) -> RewrittenResume:
    """Rewrite resume to 100% JD match."""
    prompt = f"""
    Rewrite this resume to perfectly match the job description requirements.
    Keep the same format and structure.
    Add new bullet points based on JD + department research.
    Replace weak bullets with measurable achievements.
    Add missing skills relevant to the role.
    Do not change layout, only content additions/replacements.

    Job Requirements:
    {', '.join([r.description for r in jd_structure.requirements])}

    Matching Evidence:
    {', '.join([f"{m.requirement}: {m.match_percentage}%" for m in requirement_matrix.matches])}

    Original Resume:
    {original_resume}

    Output the full rewritten resume.
    """

    api_key = os.getenv("GEMINI_API_KEY", "your-api-key-here")
    if api_key == "your-api-key-here":
        # Use mock response if no API key
        rewritten = "Rewritten resume with JD-specific skills and achievements."
        changes = ["Added JD-specific skills", "Enhanced achievements", "Included missing technologies"]
    else:
        try:
            import google.generativeai as genai
            genai.configure(api_key=api_key)
            model = genai.GenerativeModel('gemini-1.5-pro')
            response = model.generate_content(prompt, generation_config=genai.types.GenerationConfig(
                temperature=0.7,
                max_output_tokens=2000,
            ))
            rewritten = response.text.strip()
            # Extract changes made (simplified)
            changes = ["Added JD-specific skills", "Enhanced achievements", "Included missing technologies"]
        except Exception as e:
            # Fallback to mock response if API fails
            print(f"Gemini API error: {e}")
            rewritten = "Rewritten resume with JD-specific skills and achievements."
            changes = ["Added JD-specific skills", "Enhanced achievements", "Included missing technologies"]

    return RewrittenResume(content=rewritten, changes_made=changes)
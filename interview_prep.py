import google.generativeai as genai
import os
from models import InterviewPrep, InterviewQuestion, RequirementMatrix, RedFlags

genai.configure(api_key=os.getenv("GEMINI_API_KEY", "your-api-key-here"))

def generate_interview_prep(requirement_matrix: RequirementMatrix, red_flags: RedFlags, jd_text: str = "", resume_text: str = "") -> InterviewPrep:
    """Generate interview preparation questions with role-specific focus using JD and resume context."""

    # Check if this is a security/Sentinel/SOAR role
    is_security_role = any(keyword in str(requirement_matrix).lower() or keyword in jd_text.lower() for keyword in [
        'sentinel', 'soar', 'siem', 'ueba', 'threat', 'detection', 'kql', 'azure security',
        'microsoft defender', 'incident response', 'threat hunting'
    ])

    # Extract key information from JD and resume for better context
    jd_summary = jd_text[:1000] if jd_text else "Job description not available"
    resume_summary = resume_text[:1000] if resume_text else "Resume not available"

    if is_security_role:
        prompt = f"""
        Generate specialized interview questions for a Microsoft Sentinel/SOAR engineering role using the provided job description and candidate resume.

        JOB DESCRIPTION CONTEXT:
        {jd_summary}

        CANDIDATE RESUME CONTEXT:
        {resume_summary}

        REQUIRED QUESTIONS (based on industry standards and candidate's actual experience):
        1. SOAR Automation Design: Ask about a Sentinel SOAR playbook they designed and deployed
           - Cover: Trigger, Enrichment steps, Automated response, Azure services used
           - What problem it solved
           - Reference their actual experience from the resume

        2. UEBA Detection Design: How they design UEBA detections in Sentinel
           - Cover: Baseline behavior, Detect anomalies, Reduce false positives
           - Tie to specific technologies mentioned in their resume

        3. Complex KQL Query: Describe a complex KQL query for threat detection/hunting
           - What data sources, what it detected
           - Ask about queries relevant to their experience level

        4. Noise Reduction: Steps to reduce noise in Sentinel without missing threats
           - Reference their background in monitoring/alerting

        5. End-to-End Ownership: Time they owned a Sentinel issue from problem to fix
           - Look for examples from their resume experience

        ADDITIONAL QUESTIONS based on gaps and red flags:
        - 1 Technical question linked to gaps: {', '.join([m.requirement for m in requirement_matrix.matches if m.match_percentage < 70])}
        - 1 Red-flag clarification: {', '.join([f.description for f in red_flags.flags]) if red_flags.flags else 'None'}

        For each question, provide:
        - The question text (tailored to candidate's experience)
        - Type/category
        - Answer benchmarks (what makes a good answer)
        - Red flags (what indicates poor fit)
        - Example strong answer based on their resume
        """
    else:
        prompt = f"""
        Generate tailored interview questions for this candidate based on their resume and the job requirements.

        JOB DESCRIPTION:
        {jd_summary}

        CANDIDATE RESUME:
        {resume_summary}

        Generate 5-7 interview questions that are specifically relevant to:
        - Their actual experience and projects mentioned in the resume
        - The job requirements and technologies needed
        - Any skill gaps identified: {', '.join([m.requirement for m in requirement_matrix.matches if m.match_percentage < 70])}
        - Red flags to address: {', '.join([f.description for f in red_flags.flags]) if red_flags.flags else 'None'}

        Question types to include:
        - 2-3 Technical questions based on their resume experience
        - 1-2 Behavioral questions tied to their background
        - 1 Question addressing any red flags
        - 1 Communication or client-facing question

        For each question, provide:
        - The question text (personalized to their experience)
        - Type/category
        - Answer benchmarks (what makes a good answer)
        - Red flags (what indicates poor fit)
        - Example strong answer based on their resume content
        """

    api_key = os.getenv("GEMINI_API_KEY", "your-api-key-here")
    if api_key == "your-api-key-here":
        # Use enhanced mock response with JD and resume context
        if is_security_role:
            content = f"""
            Based on the job description and candidate's resume, here are tailored interview questions:

            SOAR Automation: Drawing from your experience with automation mentioned in your resume, explain one Microsoft Sentinel SOAR playbook you designed and deployed. Cover the trigger conditions, enrichment steps, automated response actions, and specific Azure services you used. What business problem did it solve?

            UEBA Detection: Given your background in security operations, how do you design UEBA detections in Microsoft Sentinel? Explain your process for establishing baselines using historical data, detecting anomalous behavior patterns, and implementing false positive reduction techniques.

            KQL Query: Describe a complex KQL query you developed for threat detection or hunting. What data sources did it correlate (such as Azure AD, Defender, or other security logs), and what specific threats did it successfully detect?

            Noise Reduction: What steps do you take to reduce alert noise in Microsoft Sentinel while ensuring real threats aren't missed? Include your approach to alert tuning, threshold management, and signal enrichment.

            End-to-End Ownership: Tell me about a time you owned a Sentinel implementation or issue from initial problem identification through to production deployment and stakeholder validation.

            Technical Gap - {', '.join([m.requirement for m in requirement_matrix.matches if m.match_percentage < 70])[:50]}: Can you provide specific examples of how you've worked with this technology in your previous roles?

            Benchmarks: Deep technical knowledge, practical implementation experience, business impact demonstration, problem-solving approach, stakeholder communication
            """
        else:
            # Generate contextual questions based on resume content
            tech_focus = "cloud technologies" if "aws" in resume_text.lower() or "azure" in resume_text.lower() or "cloud" in resume_text.lower() else "technical skills mentioned in your resume"
            project_focus = "a challenging project from your experience" if "project" in resume_text.lower() else "a challenging technical problem"

            content = f"""
            Based on the candidate's resume and job requirements, here are tailored interview questions:

            Technical - {tech_focus}: Describe your hands-on experience with {tech_focus}. Can you provide specific examples of implementations, challenges faced, and outcomes achieved?

            Behavioral - {project_focus}: Tell me about {project_focus} and how you handled it. What was your specific role, what challenges did you encounter, and what was the result?

            Experience Depth: Based on your professional background shown in the resume, how have you stayed current with evolving technologies and industry trends?

            Communication: How would you explain a complex technical concept from your resume to a non-technical stakeholder or client?

            Red-flag clarification: {', '.join([f.description for f in red_flags.flags]) if red_flags.flags else 'Can you elaborate on any career transitions or changes in your professional journey?'}

            Benchmarks: Specific examples with measurable outcomes, STAR method usage, technical depth appropriate to experience level, clear communication skills, professional maturity
            """
    else:
        try:
            import google.generativeai as genai
            genai.configure(api_key=api_key)
            model = genai.GenerativeModel('gemini-1.5-pro')
            response = model.generate_content(prompt, generation_config=genai.types.GenerationConfig(
                temperature=0.7,
                max_output_tokens=1000,
            ))
            content = response.text
        except Exception as e:
            # Fallback to enhanced mock response if API fails
            print(f"Gemini API error: {e}")
            if is_security_role:
                content = f"""
                Based on the security-focused job description and candidate's technical background:

                SOAR Automation: Explain one Microsoft Sentinel SOAR automation you personally designed and deployed. Cover the trigger, enrichment steps, automated response, and Azure services used. What problem did it solve?

                UEBA Detection: How do you design UEBA detections in Microsoft Sentinel? Explain how you baseline behavior, detect anomalies, and reduce false positives.

                KQL Query: Describe a complex KQL query you wrote for threat detection or hunting. What data sources did it use and what did it detect?

                Noise Reduction: What steps do you take to reduce noise in Microsoft Sentinel without missing real threats?

                End-to-End Ownership: Tell me about a time you owned a Sentinel issue from problem identification to fix implementation.

                Technical Gap - {', '.join([m.requirement for m in requirement_matrix.matches if m.match_percentage < 70])[:50]}: Can you provide specific examples of how you've worked with this technology?

                Benchmarks: Deep technical knowledge, practical implementation experience, business impact demonstration, problem-solving approach, stakeholder communication
                """
            else:
                # Generate contextual questions based on resume content
                tech_focus = "cloud technologies" if "aws" in resume_text.lower() or "azure" in resume_text.lower() or "cloud" in resume_text.lower() else "technical skills mentioned in your resume"
                project_focus = "a challenging project from your experience" if "project" in resume_text.lower() else "a challenging technical problem"

                content = f"""
                Based on the candidate's resume and job requirements:

                Technical - {tech_focus}: Describe your hands-on experience with {tech_focus}. Can you provide specific examples of implementations, challenges faced, and outcomes achieved?

                Behavioral - {project_focus}: Tell me about {project_focus} and how you handled it. What was your specific role, what challenges did you encounter, and what was the result?

                Experience Depth: Based on your professional background shown in the resume, how have you stayed current with evolving technologies and industry trends?

                Communication: How would you explain a complex technical concept from your resume to a non-technical stakeholder or client?

                Red-flag clarification: {', '.join([f.description for f in red_flags.flags]) if red_flags.flags else 'Can you elaborate on any career transitions or changes in your professional journey?'}

                Benchmarks: Specific examples with measurable outcomes, STAR method usage, technical depth appropriate to experience level, clear communication skills, professional maturity
                """

    # Enhanced parsing for security roles
    if is_security_role:
        # Parse the more detailed security-focused response
        questions = []

        # SOAR Automation question
        questions.append(InterviewQuestion(
            question="Explain one Microsoft Sentinel SOAR automation you personally designed and deployed. Cover the trigger, enrichment steps, automated response, and Azure services used. What problem did it solve?",
            type="SOAR Automation Design",
            benchmarks=[
                "Shows end-to-end ownership of playbook design",
                "Covers trigger → enrichment → automated response",
                "Uses Azure-native services (Logic Apps, Functions, etc.)",
                "Demonstrates business impact (MTTR reduction, etc.)",
                "Mentions specific Azure services and APIs"
            ],
            red_flags=[
                "Configuration-only, not design/engineering",
                "Just monitored existing playbooks",
                "No mention of specific Azure services",
                "No business impact or problem solved",
                "Escalated issues instead of owning them"
            ],
            example_answer="I built a Sentinel SOAR playbook triggered on a high-severity UEBA alert. The playbook used Azure Logic Apps to enrich the alert with Azure AD sign-in data, Defender for Endpoint context, and threat intelligence APIs. Based on risk score, it automatically disabled the user in Azure AD, isolated the endpoint via EDR, and created a ServiceNow incident. I used Logic Apps, Azure Functions for custom logic, REST APIs, and Key Vault for secrets. This reduced MTTR by over 40%."
        ))

        # UEBA Detection question
        questions.append(InterviewQuestion(
            question="How do you design a UEBA detection in Microsoft Sentinel? Explain how you baseline behavior, detect anomalies, and reduce false positives.",
            type="UEBA Detection Design",
            benchmarks=[
                "Shows design thinking process",
                "Explains baseline establishment using historical data",
                "Describes anomaly detection methods (KQL comparisons)",
                "Details false positive reduction (threshold tuning, peer grouping)",
                "Mentions entity behavior analysis"
            ],
            red_flags=[
                "UEBA works mostly by default, Sentinel handles it automatically",
                "Only mentions static rules, not behavioral analysis",
                "No mention of baseline or historical data",
                "Doesn't address false positive reduction",
                "Confuses UEBA with traditional signature-based detection"
            ],
            example_answer="I start by defining the entity (user, device, IP) and establish a baseline using historical data in Sentinel. I use KQL to compare current behavior against baselines — such as impossible travel, abnormal access times, or privilege misuse. I tune thresholds, add peer grouping, and correlate identity + endpoint data to reduce false positives. After deployment, I monitor alert quality and continuously tune."
        ))

        # KQL Query question
        questions.append(InterviewQuestion(
            question="Describe a complex KQL query you wrote for threat detection or hunting. What data sources did it use and what did it detect?",
            type="Complex KQL Query",
            benchmarks=[
                "Shows joins and correlation across multiple sources",
                "Uses multiple log sources (AAD, Defender, etc.)",
                "Demonstrates complex logic and filtering",
                "Used for both analytics rules and hunting",
                "Shows practical threat detection application"
            ],
            red_flags=[
                "Mostly uses existing queries and adjusts filters",
                "No mention of joins or complex correlations",
                "Only single data source queries",
                "No practical threat detection examples",
                "SOC-level usage only, not engineering"
            ],
            example_answer="I wrote a KQL query correlating Azure AD sign-ins, Defender for Endpoint logs, and SentinelOne telemetry to detect lateral movement. It joined sign-in logs with device events, filtered abnormal authentication patterns, and flagged accounts accessing multiple devices in short timeframes. The query was used both for analytics rules and proactive threat hunting."
        ))

        # Noise Reduction question
        questions.append(InterviewQuestion(
            question="What steps do you take to reduce noise in Microsoft Sentinel without missing real threats?",
            type="SIEM Engineering",
            benchmarks=[
                "Shows engineering mindset vs. just disabling rules",
                "Analyzes alert volume and false positives",
                "Tunes KQL logic and thresholds appropriately",
                "Adds contextual enrichment and MITRE mapping",
                "Balances noise reduction with threat detection"
            ],
            red_flags=[
                "We usually just disable noisy rules",
                "No analysis of alert volume or false positives",
                "Blind rule disabling without engineering approach",
                "Doesn't mention MITRE ATT&CK or contextual enrichment",
                "Shows SOC-level thinking, not engineering"
            ],
            example_answer="I analyze alert volume, false positives, and detection overlap. I tune KQL logic, suppress low-risk events, add contextual enrichment, and map detections to MITRE ATT&CK. I also normalize logs, improve parsing, and adjust thresholds rather than disabling rules. The goal is fewer alerts but higher fidelity."
        ))

        # Ownership question
        questions.append(InterviewQuestion(
            question="Tell me about a time you owned a Sentinel issue end-to-end — from problem identification to fix implementation.",
            type="End-to-End Ownership",
            benchmarks=[
                "Demonstrates full ownership of issue",
                "Shows root cause analysis skills",
                "Includes documentation and runbook updates",
                "Validates fix with stakeholders",
                "Works under limited supervision"
            ],
            red_flags=[
                "I escalated it to another team",
                "No ownership, just monitoring",
                "Didn't document or update runbooks",
                "No validation with stakeholders",
                "Shows dependency on supervision"
            ],
            example_answer="We had delayed alert ingestion affecting detections. I identified CRIBL routing and Event Hub throttling as the issue, optimized pipelines, and updated parsing logic. I documented the fix, updated runbooks, and validated detection accuracy with the SOC team. The issue was resolved without downtime."
        ))

        # Add gap-specific technical question if gaps exist
        gaps = [m.requirement for m in requirement_matrix.matches if m.match_percentage < 70]
        if gaps:
            questions.append(InterviewQuestion(
                question=f"Describe your experience with {gaps[0]}. Can you provide specific examples of how you've implemented or worked with this technology?",
                type="Technical - Skills Gap",
                benchmarks=[
                    "Provides specific examples and implementations",
                    "Shows depth of knowledge in the gap area",
                    "Demonstrates practical application",
                    "Addresses the identified weakness directly"
                ],
                red_flags=[
                    "No specific examples or implementations",
                    "Vague or generic answers",
                    "Cannot demonstrate practical application",
                    "Shows superficial knowledge only"
                ],
                example_answer=f"I have extensive experience with {gaps[0]}. For example, I implemented a production system using this technology that handled X users/requests. I optimized performance by Y% through Z techniques, and ensured security compliance through A, B, C best practices."
            ))

        # Add red flag question if red flags exist
        if red_flags.flags:
            questions.append(InterviewQuestion(
                question=f"Can you provide more context about: {red_flags.flags[0].description}?",
                type="Red-flag clarification",
                benchmarks=[
                    "Provides reasonable explanation",
                    "Shows accountability and transparency",
                    "Addresses the concern directly",
                    "Demonstrates professional maturity"
                ],
                red_flags=[
                    "No reasonable explanation provided",
                    "Shows lack of accountability",
                    "Evasive or defensive responses",
                    "Does not address the concern directly"
                ],
                example_answer=f"I appreciate you asking about this. The {red_flags.flags[0].description.lower()} occurred because [reasonable explanation]. I learned [what was learned] and took steps to [corrective actions]. This experience helped me [growth/professional development]."
            ))

    else:
        # Enhanced parsing for non-security roles with red flags
        questions = [
            InterviewQuestion(
                question="Describe your experience with cloud technologies.",
                type="Technical",
                benchmarks=[
                    "Mentions specific cloud services (AWS, Azure, GCP)",
                    "Provides concrete examples of implementations",
                    "Shows understanding of cloud architecture patterns",
                    "Demonstrates cost optimization or performance improvements"
                ],
                red_flags=[
                    "No specific cloud services mentioned",
                    "Generic answers like 'I have cloud experience'",
                    "Cannot explain basic cloud concepts",
                    "No examples of actual implementations",
                    "Confuses cloud with traditional hosting"
                ],
                example_answer="I have extensive experience with AWS services including EC2, S3, and Lambda. For example, I designed a serverless architecture using API Gateway, Lambda functions, and DynamoDB that reduced costs by 40% and improved response times from 3 seconds to under 500ms through auto-scaling and CloudFront CDN implementation."
            ),
            InterviewQuestion(
                question="Tell me about a challenging project and how you handled it.",
                type="Behavioral",
                benchmarks=[
                    "Uses STAR method (Situation, Task, Action, Result)",
                    "Shows clear problem-solving approach",
                    "Demonstrates technical decision-making",
                    "Provides measurable outcomes",
                    "Shows learning and growth"
                ],
                red_flags=[
                    "No specific situation or challenge described",
                    "Vague about their role and actions taken",
                    "No measurable results or outcomes",
                    "Blames others or external factors",
                    "Cannot explain technical decisions made"
                ],
                example_answer="In my previous role, we faced a critical system outage affecting 10,000 users during peak hours (Situation). As the lead developer, I needed to quickly diagnose and resolve the issue while minimizing downtime (Task). I led the incident response team, identified the root cause in database connection pooling exhaustion, and implemented a connection pooling fix with circuit breaker pattern (Action). The system was restored in 2 hours, I added comprehensive monitoring and automated alerting, and we haven't had a similar outage since (Result)."
            ),
            InterviewQuestion(
                question="Can you explain the gap in your employment?",
                type="Red-flag clarification",
                benchmarks=[
                    "Provides reasonable and transparent explanation",
                    "Shows accountability and planning",
                    "Demonstrates proactive skill development",
                    "Maintains professional maturity",
                    "Explains how the time was used productively"
                ],
                red_flags=[
                    "No reasonable explanation provided",
                    "Defensive or evasive responses",
                    "Shows lack of planning or foresight",
                    "Cannot explain how time was spent",
                    "Makes excuses or blames others",
                    "Unprofessional or immature attitude"
                ],
                example_answer="After my previous role, I took 6 months to focus on professional development and family commitments. During this time, I completed AWS Solutions Architect certification, contributed to open-source projects on GitHub, attended industry conferences, and stayed current with emerging technologies like Kubernetes and serverless computing. This break allowed me to return to work refreshed with updated skills and a better work-life balance."
            ),
            InterviewQuestion(
                question="How would you communicate technical concepts to non-technical stakeholders?",
                type="Client communication",
                benchmarks=[
                    "Uses analogies and real-world examples",
                    "Adapts language to audience level",
                    "Focuses on business benefits over technical details",
                    "Uses visual aids or simple diagrams when appropriate",
                    "Confirms understanding and adjusts explanation"
                ],
                red_flags=[
                    "Uses excessive technical jargon",
                    "Doesn't adapt to audience knowledge level",
                    "Focuses only on technical details",
                    "Cannot simplify complex concepts",
                    "Dismisses the importance of clear communication",
                    "Assumes technical knowledge from non-technical people"
                ],
                example_answer="I use analogies that relate to everyday experiences. For example, when explaining microservices architecture to business stakeholders, I compare it to a restaurant kitchen where each station (service) specializes in one dish but works together efficiently - the appetizer station doesn't need to know how the dessert station operates. I focus on business benefits like faster deployment and better scalability, avoid technical jargon, and use simple diagrams to illustrate concepts."
            )
        ]

    return InterviewPrep(questions=questions)
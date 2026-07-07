import os
from src.utils import ensure_directories, logger

# We import these inside the functions to handle environments where they aren't installed yet.
# Since this script runs after pip install, they should be available.

def create_job_description():
    """Creates the reference job description file."""
    jd_content = """Position: Senior Data Scientist and Machine Learning Engineer
Location: Remote
Overview:
We are looking for a Senior Data Scientist / Machine Learning Engineer to design, build, and deploy ML models. You will work with large datasets, build data pipelines, train machine learning algorithms, and deploy them on cloud platforms.

Required Skills:
- Python, SQL, Machine Learning, Deep Learning, Scikit-learn, PyTorch, Pandas, Numpy
- Cloud Platforms: AWS (Amazon Web Services), Docker, Git, GitHub
- Soft Skills: Leadership, Communication, Problem Solving

Required Experience:
- 5+ years of professional experience in software engineering, machine learning, or data science.

Education:
- Master's degree or PhD in Computer Science, Statistics, Mathematics, or a related technical field.
"""
    jd_path = os.path.join("data", "job_description.txt")
    with open(jd_path, "w", encoding="utf-8") as f:
        f.write(jd_content)
    logger.info(f"Created sample job description at {jd_path}")

def generate_pdf_resume(file_path: str, candidate_name: str, degree: str, exp_years: int, skills: list, summary: str, history: list):
    """Generates a candidate resume in PDF format using reportlab."""
    from reportlab.lib.pagesizes import letter
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    
    doc = SimpleDocTemplate(file_path, pagesize=letter, rightMargin=72, leftMargin=72, topMargin=72, bottomMargin=72)
    styles = getSampleStyleSheet()
    
    # Custom styles
    name_style = ParagraphStyle(
        'NameStyle',
        parent=styles['Heading1'],
        fontSize=24,
        leading=28,
        spaceAfter=6
    )
    section_style = ParagraphStyle(
        'SectionStyle',
        parent=styles['Heading2'],
        fontSize=14,
        leading=18,
        spaceBefore=12,
        spaceAfter=6
    )
    body_style = ParagraphStyle(
        'BodyStyle',
        parent=styles['Normal'],
        fontSize=10,
        leading=14,
        spaceAfter=6
    )
    
    story = []
    
    # Header
    story.append(Paragraph(candidate_name, name_style))
    story.append(Paragraph(f"Email: {candidate_name.lower().replace(' ', '')}@example.com | Phone: (555) 019-2834 | San Francisco, CA", body_style))
    story.append(Spacer(1, 10))
    
    # Summary
    story.append(Paragraph("Professional Summary", section_style))
    story.append(Paragraph(summary, body_style))
    
    # Experience Section
    story.append(Paragraph("Work Experience", section_style))
    story.append(Paragraph(f"Total Professional Experience: {exp_years} years", body_style))
    for job in history:
        story.append(Paragraph(f"<b>{job['title']}</b> - {job['company']} ({job['dates']})", body_style))
        story.append(Paragraph(job['desc'], body_style))
        story.append(Spacer(1, 4))
        
    # Education
    story.append(Paragraph("Education", section_style))
    story.append(Paragraph(degree, body_style))
    
    # Skills
    story.append(Paragraph("Technical Skills", section_style))
    story.append(Paragraph(", ".join(skills), body_style))
    
    doc.build(story)
    logger.info(f"Generated PDF resume: {file_path}")

def generate_docx_resume(file_path: str, candidate_name: str, degree: str, exp_years: int, skills: list, summary: str, history: list):
    """Generates a candidate resume in DOCX format using python-docx."""
    import docx
    
    doc = docx.Document()
    
    # Title/Header
    doc.add_heading(candidate_name, level=0)
    doc.add_paragraph(f"Email: {candidate_name.lower().replace(' ', '')}@example.com | Phone: (555) 123-4567 | Boston, MA")
    
    # Summary
    doc.add_heading("Professional Summary", level=1)
    doc.add_paragraph(summary)
    
    # Skills
    doc.add_heading("Technical Skills", level=1)
    doc.add_paragraph(", ".join(skills))
    
    # Work Experience
    doc.add_heading("Work Experience", level=1)
    doc.add_paragraph(f"Professional Experience: {exp_years} years")
    for job in history:
        doc.add_heading(f"{job['title']} at {job['company']}", level=2)
        doc.add_paragraph(f"Dates: {job['dates']}")
        doc.add_paragraph(job['desc'])
        
    # Education
    doc.add_heading("Education", level=1)
    doc.add_paragraph(degree)
    
    # Add a table just to verify DOCX table text extraction
    doc.add_heading("Certifications", level=1)
    table = doc.add_table(rows=1, cols=2)
    hdr_cells = table.rows[0].cells
    hdr_cells[0].text = 'Certification Name'
    hdr_cells[1].text = 'Year'
    
    row_cells = table.add_row().cells
    row_cells[0].text = 'Certified Python Developer'
    row_cells[1].text = '2022'
    
    doc.save(file_path)
    logger.info(f"Generated DOCX resume: {file_path}")

def generate_txt_resume(file_path: str, candidate_name: str, degree: str, exp_years: int, skills: list, summary: str, history: list):
    """Generates a candidate resume in TXT format."""
    lines = [
        candidate_name,
        "=" * len(candidate_name),
        f"Email: {candidate_name.lower().replace(' ', '')}@example.com | Phone: (555) 987-6543 | Seattle, WA",
        "",
        "PROFESSIONAL SUMMARY",
        "--------------------",
        summary,
        "",
        "TECHNICAL SKILLS",
        "----------------",
        ", ".join(skills),
        "",
        "WORK EXPERIENCE",
        "---------------",
        f"Total Experience: {exp_years} years",
        ""
    ]
    
    for job in history:
        lines.extend([
            f"{job['title']} | {job['company']}",
            f"Employment Period: {job['dates']}",
            job['desc'],
            ""
        ])
        
    lines.extend([
        "EDUCATION",
        "---------",
        degree
    ])
    
    content = "\n".join(lines)
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(content)
    logger.info(f"Generated TXT resume: {file_path}")

def generate_all_resumes():
    """Generates 11 sample resumes with diverse qualifications."""
    resumes_dir = os.path.join("data", "resumes")
    if not os.path.exists(resumes_dir):
        os.makedirs(resumes_dir)
        
    # Candidate 1: Alice Smith (PDF) - Senior ML Engineer (Perfect Match)
    generate_pdf_resume(
        file_path=os.path.join(resumes_dir, "alice_smith.pdf"),
        candidate_name="Alice Smith",
        degree="Master of Science in Computer Science, Stanford University (2020)",
        exp_years=5,
        skills=["Python", "SQL", "Machine Learning", "Deep Learning", "Scikit-learn", "PyTorch", "Pandas", "Numpy", "AWS", "Docker", "Git", "GitHub", "Leadership"],
        summary="Highly motivated Senior Machine Learning Engineer with 5 years of professional experience building, scaling, and deploying deep learning models in the cloud.",
        history=[
            {"title": "Senior Machine Learning Engineer", "company": "TechCorp Solutions", "dates": "2022 - Present", "desc": "Lead a team of 4 engineers to design and deploy deep learning models on AWS using PyTorch. Built scalable real-time training pipelines utilizing Docker. Used Pandas, Numpy, and Scikit-learn for model prototyping and feature engineering."},
            {"title": "Machine Learning Developer", "company": "DataDynamics", "dates": "2020 - 2022", "desc": "Implemented machine learning models in Python. Maintained SQL databases and structured data ingestion pipelines. Worked with Git/GitHub for version control."}
        ]
    )
    
    # Candidate 2: Bob Jones (DOCX) - Frontend Developer (Low Match)
    generate_docx_resume(
        file_path=os.path.join(resumes_dir, "bob_jones.docx"),
        candidate_name="Bob Jones",
        degree="Bachelor of Science in Web Design & Interactive Media, Boston College (2022)",
        exp_years=3,
        skills=["HTML", "CSS", "React", "Angular", "Vue", "JavaScript", "TypeScript", "Tailwind", "Bootstrap", "Git", "GitHub", "Communication"],
        summary="Creative Frontend Developer with 3 years of experience crafting interactive web applications. Expert in modern JavaScript frameworks and responsive designs.",
        history=[
            {"title": "Frontend Engineer", "company": "PixelPerfect Agency", "dates": "2023 - Present", "desc": "Built client-facing web portals using React, TypeScript, and Tailwind CSS. Integrated REST APIs and collaborated with designers. Version control via Git/GitHub."},
            {"title": "Web Developer", "company": "CreativeMinds LLC", "dates": "2022 - 2023", "desc": "Developed layouts in HTML/CSS. Maintained company web systems and optimized page speed."}
        ]
    )
    
    # Candidate 3: Charlie Brown (TXT) - Data Scientist (Good Match)
    generate_txt_resume(
        file_path=os.path.join(resumes_dir, "charlie_brown.txt"),
        candidate_name="Charlie Brown",
        degree="PhD in Statistics, University of Washington (2021)",
        exp_years=4,
        skills=["Python", "R", "SQL", "Machine Learning", "Pandas", "Numpy", "Scikit-learn", "Tableau", "Git", "Problem Solving"],
        summary="Data Scientist with a PhD in Statistics and 4 years of experience translating complex business requirements into machine learning solutions.",
        history=[
            {"title": "Data Scientist", "company": "Insight Analytics", "dates": "2021 - Present", "desc": "Developed predictive models in Python using Scikit-learn and Pandas. Conducted statistical hypothesis tests. Created dashboards in Tableau to share insights with stakeholders. Used SQL for data extraction."},
            {"title": "Statistical Researcher", "company": "UW Research Lab", "dates": "2019 - 2021", "desc": "Applied statistical modeling and data analysis using Python and R. Published research papers on multivariate regression models."}
        ]
    )
    
    # Candidate 4: Diana Prince (PDF) - DevOps Engineer (Medium-Low Match)
    generate_pdf_resume(
        file_path=os.path.join(resumes_dir, "diana_prince.pdf"),
        candidate_name="Diana Prince",
        degree="Bachelor of Science in Information Technology, Rutgers University (2018)",
        exp_years=6,
        skills=["AWS", "Azure", "Docker", "Kubernetes", "Jenkins", "Linux", "Terraform", "Ansible", "Git", "Python", "Bash", "Shell scripting", "CI/CD"],
        summary="DevOps Engineer with 6 years of experience automating cloud infrastructure, managing CI/CD pipelines, and provisioning containers.",
        history=[
            {"title": "Senior DevOps Engineer", "company": "CloudScale Inc", "dates": "2020 - Present", "desc": "Managed multi-region AWS cloud architectures. Provisioned infrastructure using Terraform. Wrote Python and Bash scripts for systems automation. Maintained Docker and Kubernetes environments."},
            {"title": "Systems Administrator", "company": "NetOps Corp", "dates": "2018 - 2020", "desc": "Administered Linux servers, automated backups, and managed GitHub repositories."}
        ]
    )
    
    # Candidate 5: Evan Wright (DOCX) - Backend Engineer (Medium Match)
    generate_docx_resume(
        file_path=os.path.join(resumes_dir, "evan_wright.docx"),
        candidate_name="Evan Wright",
        degree="Bachelor of Science in Software Engineering, Northeastern University (2023)",
        exp_years=2,
        skills=["Python", "Django", "Flask", "FastAPI", "PostgreSQL", "MySQL", "Redis", "REST API", "Docker", "Git", "GitHub", "Teamwork"],
        summary="Backend Software Engineer with 2 years of experience building reliable and scalable web APIs in Python.",
        history=[
            {"title": "Backend Developer", "company": "AppForge Systems", "dates": "2023 - Present", "desc": "Developed and maintained RESTful APIs using Python, Django, and PostgreSQL. Utilized Redis for caching. Deployed server containers using Docker."}
        ]
    )
    
    # Candidate 6: Fiona Gallagher (TXT) - Full Stack Engineer (Medium Match)
    generate_txt_resume(
        file_path=os.path.join(resumes_dir, "fiona_gallagher.txt"),
        candidate_name="Fiona Gallagher",
        degree="Bachelor of Science in Computer Science, University of Illinois (2017)",
        exp_years=7,
        skills=["React", "Node.js", "Express.js", "Python", "Flask", "MongoDB", "PostgreSQL", "AWS", "Docker", "Git", "GitHub", "CI/CD", "Leadership"],
        summary="Senior Full Stack Software Engineer with 7 years of experience engineering production-grade web systems from frontend to database and cloud hosting.",
        history=[
            {"title": "Full Stack Engineer", "company": "Synergy Solutions", "dates": "2020 - Present", "desc": "Architected single page web apps with React. Wrote Python Flask and Node.js APIs. Deployed applications on AWS using Docker. Mentored junior software developers."},
            {"title": "Software Engineer", "company": "TechStart Inc", "dates": "2017 - 2020", "desc": "Maintained frontend components and SQL database schemas. Set up GitHub action pipelines."}
        ]
    )
    
    # Candidate 7: George Costanza (PDF) - Product Manager (Low Match)
    generate_pdf_resume(
        file_path=os.path.join(resumes_dir, "george_costanza.pdf"),
        candidate_name="George Costanza",
        degree="Bachelor of Business Administration, Queens College (2016)",
        exp_years=8,
        skills=["Project management", "Product management", "Agile", "Scrum", "Jira", "Confluence", "Leadership", "Communication", "Teamwork"],
        summary="Detail-oriented Product and Project Manager with 8 years of experience leading cross-functional teams in agile software development environments.",
        history=[
            {"title": "Senior Product Manager", "company": "Vandelay Industries", "dates": "2020 - Present", "desc": "Led product roadmap for software suites. Facilitated Scrum meetings and wrote Jira tickets. Coordinated communication between business developers and engineers."},
            {"title": "Project Coordinator", "company": "Yankee Enterprises", "dates": "2016 - 2020", "desc": "Tracked milestone deliveries and scheduled sprint planning sessions."}
        ]
    )
    
    # Candidate 8: Hannah Abbott (DOCX) - Junior Data Analyst (Medium-Low Match)
    generate_docx_resume(
        file_path=os.path.join(resumes_dir, "hannah_abbott.docx"),
        candidate_name="Hannah Abbott",
        degree="Bachelor of Science in Mathematics, University of Massachusetts (2024)",
        exp_years=1,
        skills=["Python", "SQL", "Excel", "Tableau", "Power BI", "Numpy", "Pandas", "Communication"],
        summary="Enthusiastic Junior Data Analyst with 1 year of internship experience performing statistical analyses and cleaning data datasets.",
        history=[
            {"title": "Data Analyst Intern", "company": "Apex Analytics", "dates": "2024", "desc": "Queried SQL databases to generate monthly reports. Maintained Pandas scripts in Python. Designed interactive dashboards in Tableau and Power BI."}
        ]
    )
    
    # Candidate 9: Ian Malcolm (TXT) - Research Scientist (High Match)
    generate_txt_resume(
        file_path=os.path.join(resumes_dir, "ian_malcolm.txt"),
        candidate_name="Ian Malcolm",
        degree="PhD in Applied Mathematics, Princeton University (2015)",
        exp_years=10,
        skills=["Python", "Machine Learning", "Deep Learning", "NLP", "Computer Vision", "Tensorflow", "PyTorch", "Scikit-learn", "Numpy", "Scipy", "Leadership", "Problem Solving"],
        summary="Distinguished ML Research Scientist with a PhD and 10 years of experience designing cutting-edge machine learning and deep learning neural architectures.",
        history=[
            {"title": "Principal ML Researcher", "company": "Cybernetics Institute", "dates": "2019 - Present", "desc": "Led research initiatives on Deep Learning and Natural Language Processing. Deployed PyTorch models. Wrote Python, Numpy, and Scipy algorithms for complex mathematical processes."},
            {"title": "Machine Learning Engineer", "company": "InGen BioTech", "dates": "2015 - 2019", "desc": "Designed computer vision and deep learning classifiers using Tensorflow and Scikit-learn. Maintained high coding standards with Git."}
        ]
    )
    
    # Candidate 10: Julia Roberts (PDF) - HR Specialist (No Match)
    generate_pdf_resume(
        file_path=os.path.join(resumes_dir, "julia_roberts.pdf"),
        candidate_name="Julia Roberts",
        degree="Bachelor of Arts in Psychology, University of Southern California (2021)",
        exp_years=3,
        skills=["Communication", "Leadership", "Teamwork", "Excel", "Project Management"],
        summary="Human Resources Generalist with 3 years of experience managing talent acquisition, onboarding, and employee relations.",
        history=[
            {"title": "HR Generalist", "company": "OmniCorp Global", "dates": "2022 - Present", "desc": "Managed recruiting workflows and conducted phone interviews. Coordinated employee training sessions. Maintained records in Excel."},
            {"title": "HR Assistant", "company": "Prime Recruiting", "dates": "2021 - 2022", "desc": "Drafted job offer letters, scheduled interviews, and updated candidate tracking software."}
        ]
    )
    
    # Candidate 11: Kevin Mitnick (DOCX) - Security Specialist (Low Match)
    generate_docx_resume(
        file_path=os.path.join(resumes_dir, "kevin_mitnick.docx"),
        candidate_name="Kevin Mitnick",
        degree="Associate of Applied Science in Cyber Security, ITT Technical Institute (2012)",
        exp_years=12,
        skills=["Linux", "Bash", "Powershell", "Python", "SQL", "Git", "GitHub", "Communication", "Problem Solving"],
        summary="Veteran Cybersecurity Analyst with 12 years of experience in network penetration testing, system auditing, and shell scripting.",
        history=[
            {"title": "Senior Security Consultant", "company": "Mitnick Security", "dates": "2018 - Present", "desc": "Conducted ethical hacking audits on enterprise Linux servers. Wrote Bash and Python scripts to automate vulnerability scans. Collaborated with DevOps teams to secure Git repositories."},
            {"title": "Information Security Officer", "company": "GlobalBank Corp", "dates": "2012 - 2018", "desc": "Monitored firewalls, responded to network intrusions, and reviewed SQL access logs."}
        ]
    )

def setup_test_data():
    """Sets up the entire test dataset including job description and 11 resumes."""
    logger.info("Setting up directories...")
    ensure_directories()
    
    logger.info("Generating job description...")
    create_job_description()
    
    logger.info("Generating candidate resumes...")
    generate_all_resumes()
    
    logger.info("Test dataset setup completed successfully!")

if __name__ == "__main__":
    setup_test_data()

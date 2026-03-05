import cv2
import pytesseract
import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Skills database
SKILLS = [
    "python", "machine learning", "deep learning", "nlp",
    "data analysis", "sql", "java", "c++", "javascript",
    "opencv", "tensorflow", "pandas", "numpy",
    "css", "github"
]

# Clean text function
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    words = text.split()
    words = [w for w in words if w not in ENGLISH_STOP_WORDS]
    return " ".join(words)

# Extract skills
def extract_skills(text):
    return {skill for skill in SKILLS if skill in text}

# Resume analysis
def analyze_resume(resume_image_path, job_description):

    # Read image
    image = cv2.imread(resume_image_path)
    if image is None:
        raise FileNotFoundError("Resume image not found")

    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # OCR text extraction
    resume_text = pytesseract.image_to_string(gray, config='--oem 3 --psm 6')
    print("\nExtracted Resume Text:\n")
    print(resume_text)

    # Clean texts
    clean_resume = clean_text(resume_text)
    clean_job = clean_text(job_description)

    # TF-IDF vectorization
    tfidf = TfidfVectorizer().fit_transform([clean_resume, clean_job])

    # Cosine similarity
    score = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]

    # Skill comparison
    resume_skills = extract_skills(clean_resume)
    job_skills = extract_skills(clean_job)

    return {
        "score": float(round(score * 100, 2)),
        "matched_skills": list(resume_skills & job_skills),
        "missing_skills": list(job_skills - resume_skills)
    }

# Main program
if __name__ == "__main__":

    jd = "java css github"

    result = analyze_resume("resume_java.png", jd)

    print("\nFinal Analysis Result:\n")
    print(result)
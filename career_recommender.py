from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt

job_roles = {
    "Data Scientist":        ["python", "machine learning", "sql",
                              "statistics", "data analysis", "tensorflow"],

    "DevOps Engineer":       ["docker", "linux", "automation", "git"],

    "Backend Developer":     ["python", "java", "sql", "databases", "git"],

    "AI Engineer":           ["python", "machine learning", "deep learning",
                              "tensorflow", "data analysis", "nlp"],

    "Data Analyst":          ["sql", "excel", "python", "data visualization",
                              "statistics", "data analysis", "power bi"],

    "Frontend Developer":    ["javascript", "react", "css", "html", "ui/ux"],

    "Cybersecurity Analyst": ["networking", "linux", "ethical hacking", "python"],

    "Mobile Developer":      ["java", "kotlin", "swift", "react",
                              "apis", "ui/ux", "git"],

}

# ──  DISPLAY PROGRESS BAR ─────────────────────────────
def progress_bar(score, length=20):
    filled = int(score * length)
    bar    = "█" * filled + "░" * (length - filled)
    return bar

# ──  INPUT ───────────────────────────────────
def get_user_skills():
    while True:
        print("\n Enter at least 3 skills (comma separated)")
        print("   Example: python, sql, machine learning\n")
        raw = input("   Your skills: ").strip()

        if not raw:
            print("\n   Input cannot be empty. Please try again.")
            continue

        skills = [s.strip().lower() for s in raw.split(",")]
        skills = [s for s in skills if s]  # remove empty strings

        if len(skills) < 3:
            print(f"\n   ⚠️  You entered {len(skills)} skill(s). Please enter at least 3.")
            continue

        return skills

# ── MAIN RECOMMENDATION ENGINE ───────────────────────────────
def run_recommender():

    print("\n" + "=" * 55)
    print("\n   I will match your skills to the best career paths")
    print("   using TF-IDF weighting + Cosine Similarity.\n")
    print("=" * 55)

    while True:

        #  INPUT & SANITIZATION ─────────────────────
        user_skills = get_user_skills()

        print(f"\n   ✅ Skills received: {', '.join(user_skills)}")
        print("   ⚙️  Running similarity engine...\n")

        # Convert each role's skill list into a single string
        role_names  = list(job_roles.keys())
        role_texts  = [" ".join(skills) for skills in job_roles.values()]

        # Build TF-IDF matrix 
        vectorizer   = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform(role_texts)

        # Convert user input to the same TF-IDF vector 
        user_string = " ".join(user_skills)
        user_vector = vectorizer.transform([user_string])

        # ── COSINE SIMILARITY SCORING ────────────────
        # Measure the angle between user vector and each role vector
        scores       = cosine_similarity(user_vector, tfidf_matrix)[0]
        scored_roles = list(zip(role_names, scores))

        # ── SORT & FILTER (TOP 3) ────────────────────
        # Sort by score descending → highest match first
        scored_roles.sort(key=lambda x: x[1], reverse=True)

        # Filter → keep only Top 3 (prevent choice overload)
        top_3 = scored_roles[:3]

        # ── OUTPUT ────────────────────────────────────────────
        print("=" * 55)
        print("   🎯 Top 3 Recommended Career Paths For You:")
        print("=" * 55)

        for rank, (role, score) in enumerate(top_3, 1):
            bar = progress_bar(score)

            role_skills = set(job_roles[role])
            common_skills = role_skills.intersection(set(user_skills))

            print(f"\n   {rank}. {role}")
            print(f"      Match Score: {score * 100:.2f}% [{bar}]")
            print(f"      Matching Skills: {', '.join(common_skills)}")


        roles = [r[0] for r in top_3]
        scores = [r[1] * 100 for r in top_3]

        plt.figure(figsize=(8, 4))
        plt.barh(roles, scores)

        plt.xlabel("Match Percentage")
        plt.ylabel("Career Path")
        plt.title("Top 3 Career Recommendations")

        plt.tight_layout()
        plt.savefig("career_recommendations.png", bbox_inches="tight")
        plt.show()    

        print("\n" + "=" * 55)
        print(f"   📌 Based on: {', '.join(user_skills)}")
        print("=" * 55)

        # Show all scores for transparency
        print("\n   📊 Full Ranking (all roles):")
        print("   " + "-" * 40)
        for rank, (role, score) in enumerate(scored_roles, 1):
            bar = progress_bar(score, length=10)
            print(f"   {rank:2}. {role:25} {score:.1%}  [{bar}]")
        print("   " + "-" * 40)

        # ── ASK TO TRY AGAIN ──────────────────────────────────
        print("\n   Would you like to try different skills?")
        again = input("   Type 'yes' to try again or 'no' to exit: ").strip().lower()

        if again not in ["yes", "y"]:
            print("\n   Goodbye! Keep building your skills. 🚀")
            print("=" * 55 + "\n")
            break

# ── ENTRY POINT ──────────────────────────────────────────────
if __name__ == "__main__":
    run_recommender()
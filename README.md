# Career Recommendation System 🚀

A skill-based career recommendation system that uses **TF-IDF Vectorization** and **Cosine Similarity** to match a user's skills with the most suitable technology career paths.

## 📖 Overview

This project helps users discover career paths that align with their technical skills. The system analyzes user-entered skills and compares them against predefined skill sets for various technology roles.

Using Natural Language Processing (NLP) techniques, the program calculates similarity scores and recommends the most relevant career options.

## ✨ Features

- Skill-based career recommendations
- TF-IDF vectorization
- Cosine similarity matching
- Input validation
- Top 3 career recommendations
- Match percentage scoring
- Matching skills explanation
- Full ranking of all available roles
- Visual progress bars
- Recommendation chart visualization

## 🛠️ Technologies Used

- Python 3
- Scikit-learn
- Matplotlib

## 🧠 AI Concepts Demonstrated

- Natural Language Processing (NLP)
- TF-IDF Vectorization
- Cosine Similarity
- Recommendation Systems
- Information Retrieval
- Ranking Algorithms

## 🎯 Supported Career Roles

- Data Scientist
- AI Engineer
- Data Analyst
- Backend Developer
- Frontend Developer
- DevOps Engineer
- Mobile Developer
- Cybersecurity Analyst

## 🚀 How to Run

### Install Required Libraries

```bash
pip install scikit-learn matplotlib
```

### Run the Program

```bash
python career_recommender.py
```

### Example Input

```text
python, machine learning, sql
```

### Example Output

```text
1. AI Engineer
   Match Score: 75.32%
   Matching Skills: python, machine learning

2. Data Scientist
   Match Score: 48.15%
   Matching Skills: python, sql

3. Backend Developer
   Match Score: 11.03%
   Matching Skills: python
```

## 📊 Recommendation Visualization

The system generates a visual ranking of the top recommended career paths.

![Career Recommendations](career_recommendations.png)

## 📂 Project Structure

```text
career-recommendation-system/
│
├── career_recommender.py
├── career_recommendations.png
└── README.md
```

## 🔍 How It Works

1. User enters technical skills.
2. Skills are converted into TF-IDF vectors.
3. Career role skill profiles are vectorized.
4. Cosine similarity is calculated between the user profile and each role.
5. Roles are ranked by similarity score.
6. The top recommendations are displayed along with matching skills and a visualization chart.

## 📈 Future Improvements

- Larger career database
- Dynamic skill datasets
- Web application interface
- Resume-based recommendations
- Job posting integration
- Interactive dashboard
- Career learning roadmap suggestions

## 🌟 Project Highlights

- Demonstrates practical NLP concepts
- Uses real recommendation system techniques
- Includes data visualization
- Interactive user experience
- Clean and modular Python code
- Beginner-friendly machine learning project
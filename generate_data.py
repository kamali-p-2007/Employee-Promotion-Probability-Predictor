"""
Synthetic Dataset Generator for Employee Promotion Probability Predictor.
Generates a realistic HR analytics dataset and saves it to data/employees.csv.
"""
import os
import numpy as np
import pandas as pd


def generate_employee_data(n_samples: int = 1200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    departments = [
        "Engineering", "Sales", "Operations", "Finance",
        "Marketing", "HR", "Product", "Analytics"
    ]
    education_levels = ["Bachelor's", "Master's", "PhD", "Below Bachelor's"]
    regions = ["North", "South", "East", "West", "Central"]

    department = rng.choice(departments, size=n_samples, p=[0.22, 0.18, 0.15, 0.10, 0.10, 0.08, 0.09, 0.08])
    education = rng.choice(education_levels, size=n_samples, p=[0.55, 0.30, 0.08, 0.07])
    region = rng.choice(regions, size=n_samples)

    age = rng.integers(22, 60, size=n_samples)
    length_of_service = np.clip(rng.integers(1, 20, size=n_samples), 1, np.maximum(1, age - 21))
    no_of_trainings = rng.choice([1, 2, 3, 4, 5], size=n_samples, p=[0.52, 0.25, 0.13, 0.07, 0.03])
    previous_year_rating = rng.choice([1, 2, 3, 4, 5], size=n_samples, p=[0.07, 0.13, 0.35, 0.27, 0.18])
    kpis_met_80 = rng.choice([0, 1], size=n_samples, p=[0.58, 0.42])
    awards_won = rng.choice([0, 1], size=n_samples, p=[0.93, 0.07])
    avg_training_score = np.clip(rng.normal(loc=68, scale=14, size=n_samples).round(0), 35, 100).astype(int)
    projects_completed = np.clip(rng.poisson(lam=4, size=n_samples) + (kpis_met_80 * 2), 1, 15)
    overtime_hours_monthly = np.clip(rng.normal(loc=12, scale=8, size=n_samples).round(1), 0, 45)
    manager_feedback_score = np.clip(
        previous_year_rating * 0.7 + rng.normal(loc=1.2, scale=0.6, size=n_samples), 1.0, 5.0
    ).round(1)

    # Calculate underlying promotion probability using a realistic logistic function
    edu_bonus = np.where(education == "PhD", 0.6, np.where(education == "Master's", 0.35, np.where(education == "Bachelor's", 0.1, -0.2)))
    dept_bonus = np.where(np.isin(department, ["Engineering", "Product", "Analytics"]), 0.25, 0.0)

    log_odds = (
        -5.8
        + 0.75 * previous_year_rating
        + 1.35 * kpis_met_80
        + 1.85 * awards_won
        + 0.045 * (avg_training_score - 60)
        + 0.18 * projects_completed
        + 0.35 * manager_feedback_score
        + 0.06 * np.minimum(length_of_service, 8)
        + 0.02 * overtime_hours_monthly
        - 0.12 * (no_of_trainings - 1)
        + edu_bonus
        + dept_bonus
        + rng.normal(0, 0.55, size=n_samples)
    )
    prob = 1 / (1 + np.exp(-log_odds))
    is_promoted = (rng.random(n_samples) < prob).astype(int)

    df = pd.DataFrame({
        "employee_id": [f"EMP-{1001 + i}" for i in range(n_samples)],
        "department": department,
        "region": region,
        "education": education,
        "age": age,
        "length_of_service": length_of_service,
        "no_of_trainings": no_of_trainings,
        "previous_year_rating": previous_year_rating,
        "kpis_met_80": kpis_met_80,
        "awards_won": awards_won,
        "avg_training_score": avg_training_score,
        "projects_completed": projects_completed,
        "overtime_hours_monthly": overtime_hours_monthly,
        "manager_feedback_score": manager_feedback_score,
        "is_promoted": is_promoted,
    })
    return df


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    df = generate_employee_data()
    output_path = os.path.join("data", "employees.csv")
    df.to_csv(output_path, index=False)
    print(f"Generated {len(df)} records -> {output_path} (Promotion rate: {df['is_promoted'].mean():.2%})")

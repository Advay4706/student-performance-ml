# Student Performance Predictor
### Machine Learning | Linear Regression | Python

A supervised machine learning project that predicts a student's academic performance based on study habits and lifestyle factors using Linear Regression.

---

## Results

| Metric | Score |
|--------|-------|
| R2 Score | 0.8343 |
| MSE | 23.88 |
| RMSE | 4.89 |

> The model explains **83% of the variance** in student performance with an average prediction error of ~5 marks.

---

## Project Preview

![Results](results.png)

---

## Dataset

**Source:** [Kaggle - Student Performance (Multiple Linear Regression)](https://www.kaggle.com/datasets/nikhil7280/student-performance-multiple-linear-regression)

| Feature | Description |
|---------|-------------|
| Hours Studied | Total hours spent studying |
| Previous Scores | Scores from previous tests |
| Extracurricular Activities | Whether student participates (Yes/No) |
| Sleep Hours | Average sleep hours per day |
| Sample Question Papers Practiced | Number of practice papers done |
| **Performance Index** | **Target variable (10-100)** |

- 10,000 student records
- No missing values

---

## ML Pipeline

```
Data Loading  ->  Preprocessing  ->  Feature Selection  ->  Model Training  ->  Evaluation  ->  Visualization
```

1. Load CSV using Pandas
2. Handle missing values
3. Encode categorical variable (Extracurricular Activities)
4. Split data 80% train / 20% test
5. Train Linear Regression model
6. Evaluate using R2 Score, MSE, RMSE
7. Visualize results with Matplotlib

---

## Key Findings

- **Hours Studied** has the highest impact (+2.51 per hour)
- **Previous Scores** is a strong predictor (+0.50 per mark)
- **Sample Papers Practiced** positively affects performance (+1.21 per paper)
- **Extracurricular Activities** slightly boosts performance (+1.53)
- **Sleep Hours** also contributes positively (+0.81 per hour)

---

## Tech Stack

- **Python 3.x**
- **Pandas** - data manipulation
- **NumPy** - numerical operations
- **Scikit-learn** - ML model
- **Matplotlib** - visualizations

---

## How to Run

**1. Clone the repository**
```bash
git clone https://github.com/YOUR_USERNAME/student-performance-ml.git
cd student-performance-ml
```

**2. Install dependencies**
```bash
pip install numpy pandas matplotlib scikit-learn
```

**3. Run the project**
```bash
python student_performance_ml.py
```

Output will print in the terminal and `results.png` will be saved in the folder.

---

## Future Improvements

- [ ] Try Random Forest and compare accuracy
- [ ] Add feature scaling
- [ ] Hyperparameter tuning
- [ ] Deploy as web app using Streamlit

---

## Author

**Advay**  
Connect with me on [GitHub](https://github.com/YOUR_USERNAME)

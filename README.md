# FUTURE_ML_02
# 🎫 Support Ticket Classification & Prioritization Using Machine Learning

## 📌 Project Overview

Customer support teams receive hundreds or thousands of support tickets every day. Manually reading and categorizing these tickets can be time-consuming and may delay the resolution of important issues.

This project develops a **Machine Learning and Natural Language Processing (NLP) based support ticket classification system** that automatically analyzes ticket text and classifies it into the appropriate service category.

The project uses **TF-IDF (Term Frequency-Inverse Document Frequency)** to convert ticket text into numerical features and **Logistic Regression** to classify support tickets.

The system is trained on the **IT Service Ticket Classification Dataset** and classifies tickets into eight different categories.

The project demonstrates an end-to-end NLP and Machine Learning workflow, including:

- Data loading
- Data cleaning
- Text preprocessing
- Stopword removal
- Lemmatization
- TF-IDF feature extraction
- Machine Learning classification
- Model evaluation
- Confusion matrix analysis
- New ticket prediction

The project is designed as a practical **decision-support system for customer support operations**.

---

# 🎯 Objectives

The main objectives of this project are:

- Analyze real-world IT support ticket data.
- Clean and preprocess ticket text.
- Remove unnecessary text elements such as URLs, punctuation, and stopwords.
- Apply lemmatization to normalize text.
- Convert text into numerical features using TF-IDF.
- Train a Machine Learning classification model.
- Automatically classify support tickets into service categories.
- Evaluate the model using accuracy, precision, recall, and F1-score.
- Analyze classification errors using a confusion matrix.
- Test the model on new unseen support tickets.
- Demonstrate how automated ticket classification can reduce manual work in support operations.

---

# 📊 Dataset

## IT Service Ticket Classification Dataset

The project uses the **IT Service Ticket Classification Dataset**.

The dataset contains text-based IT service tickets and their corresponding topic/category labels.

### Dataset Size

The original dataset used in this project contains:

**47,837 support tickets**

### Dataset Columns

The dataset contains two columns:

| Column | Description |
|---|---|
| `Document` | Text content of the support ticket |
| `Topic_group` | Category/topic assigned to the ticket |

### Ticket Categories

The dataset contains **8 categories**:

1. Access
2. Administrative rights
3. HR Support
4. Hardware
5. Internal Project
6. Miscellaneous
7. Purchase
8. Storage

### Category Distribution

| Category | Number of Tickets |
|---|---:|
| Hardware | 13,617 |
| HR Support | 10,915 |
| Access | 7,125 |
| Miscellaneous | 7,060 |
| Storage | 2,777 |
| Purchase | 2,464 |
| Internal Project | 2,119 |
| Administrative rights | 1,760 |

The dataset is therefore not perfectly balanced, with Hardware and HR Support containing more tickets than some of the smaller categories.

---

# 🛠️ Tools & Technologies

## Programming Language

- Python

## Development Environment

- Google Colab
- Jupyter Notebook
- VS Code

## Data Processing

- Pandas
- NumPy

## Natural Language Processing

- NLTK
- Regular Expressions
- Stopword Removal
- Lemmatization
- TF-IDF

## Machine Learning

- Scikit-learn
- Logistic Regression

## Visualization

- Matplotlib
- Seaborn

## Version Control

- Git
- GitHub

---

# 🔄 Project Workflow

```text
IT Service Ticket Dataset
          ↓
Data Loading
          ↓
Data Understanding
          ↓
Data Cleaning
          ↓
Text Preprocessing
          ↓
Lowercasing
          ↓
URL Removal
          ↓
Punctuation & Number Removal
          ↓
Stopword Removal
          ↓
Lemmatization
          ↓
TF-IDF Feature Extraction
          ↓
80/20 Train-Test Split
          ↓
Logistic Regression
          ↓
Ticket Category Prediction
          ↓
Model Evaluation
          ↓
Confusion Matrix
          ↓
New Ticket Prediction
          ↓
Business Interpretation
```

---

# 🧹 1. Data Cleaning

The dataset was checked for missing values and duplicate records before model development.

The following steps were performed:

- Checked dataset shape and column names.
- Checked missing values.
- Removed missing ticket text and category values.
- Removed duplicate records.
- Reset the DataFrame index.

The original dataset contained:

**47,837 records**

After cleaning:

**47,837 records remained**

This means no records were removed during the missing-value and duplicate-removal stage.

---

# 📝 2. Text Preprocessing

Natural Language Processing techniques were applied to prepare the ticket text for Machine Learning.

The following preprocessing steps were performed.

### Lowercasing

All ticket text was converted to lowercase.

### URL Removal

URLs were removed using regular expressions.

### Punctuation and Number Removal

Unnecessary punctuation, numbers, and special characters were removed.

### Tokenization

The cleaned text was split into individual words.

### Stopword Removal

Common English stopwords were removed using NLTK.

### Lemmatization

Words were converted into their base form using the NLTK WordNet Lemmatizer.

For example:

```text
issues → issue
running → running/base form depending on WordNet processing
```

The final cleaned text was stored in a new column:

```text
Clean_Text
```

---

# 🔢 3. TF-IDF Feature Extraction

Machine Learning models cannot directly understand raw text.

Therefore, **TF-IDF** was used to convert the cleaned support ticket text into numerical features.

The project used:

```python
TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2)
)
```

This configuration considers:

- Individual words (unigrams)
- Two-word combinations (bigrams)

The maximum number of features was limited to **5,000**.

### Feature Matrix

The resulting datasets were:

```text
Training features: (38,269, 5,000)

Testing features: (9,568, 5,000)
```

This means the model was trained using **38,269 tickets and 5,000 text features**.

---

# ✂️ 4. Train-Test Split

The dataset was divided using an **80/20 split**.

```text
80% → Training Data
20% → Testing Data
```

### Training Data

**38,269 tickets**

### Testing Data

**9,568 tickets**

A `random_state` of 42 was used for reproducibility, and stratified splitting was applied so that the category distribution was maintained between the training and testing datasets.

---

# 🤖 5. Machine Learning Model

## Logistic Regression

The project uses **Logistic Regression** as the classification algorithm.

```python
LogisticRegression(
    max_iter=1000
)
```

Logistic Regression was selected as a baseline model because it is effective for text classification problems involving high-dimensional TF-IDF features.

The model learns the relationship between the ticket text features and their corresponding support categories.

---

# 🏷️ 6. Ticket Category Classification

The model classifies incoming support tickets into one of eight categories:

```text
Access
Administrative rights
HR Support
Hardware
Internal Project
Miscellaneous
Purchase
Storage
```

The prediction process is:

```text
New Support Ticket
        ↓
Text Cleaning
        ↓
TF-IDF Transformation
        ↓
Logistic Regression
        ↓
Predicted Category
```

---

# 📏 7. Model Evaluation

The model was evaluated using:

- Accuracy
- Precision
- Recall
- F1-score

The evaluation was performed on the **9,568 unseen testing tickets**.

---

# 🏆 8. Final Model Results

The actual results generated by the project notebook are:

| Metric | Result |
|---|---:|
| **Accuracy** | **85.48%** |
| **Weighted Precision** | **85.87%** |
| **Weighted Recall** | **85.48%** |
| **Weighted F1-Score** | **85.47%** |

### Accuracy

The model achieved an overall classification accuracy of:

**85.48%**

This means that approximately 85 out of every 100 test tickets were assigned to the correct category.

### Precision

The weighted precision was:

**85.87%**

This indicates that the model's predicted categories were generally accurate across the different classes.

### Recall

The weighted recall was:

**85.48%**

This indicates that the model successfully identified a substantial proportion of tickets belonging to their actual categories.

### F1-Score

The weighted F1-score was:

**85.47%**

The F1-score provides a combined measure of precision and recall and indicates balanced classification performance across the dataset.

---

# 📊 9. Category-Level Performance

The classification report produced by the model shows the following results:

| Category | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Access | 0.91 | 0.87 | 0.89 | 1,425 |
| Administrative rights | 0.88 | 0.62 | 0.73 | 352 |
| HR Support | 0.86 | 0.87 | 0.87 | 2,183 |
| Hardware | 0.80 | 0.89 | 0.84 | 2,724 |
| Internal Project | 0.92 | 0.81 | 0.86 | 424 |
| Miscellaneous | 0.83 | 0.82 | 0.82 | 1,412 |
| Purchase | 0.97 | 0.87 | 0.92 | 493 |
| Storage | 0.93 | 0.82 | 0.87 | 555 |
| **Weighted Average** | **0.86** | **0.85** | **0.85** | **9,568** |

---

# 🔍 10. Category-Level Insights

The model performed particularly well for the **Purchase** category, achieving an F1-score of **0.92**.

The **Access** category achieved an F1-score of **0.89**, while **HR Support** achieved **0.87**.

The **Administrative rights** category had the lowest recall at **0.62**, indicating that the model had more difficulty identifying all tickets belonging to this category.

The **Hardware** category had a high recall of **0.89**, but its precision was lower at **0.80**, indicating that some tickets predicted as Hardware actually belonged to other categories.

These differences show why evaluating individual categories is important instead of relying only on overall accuracy.

---

# 📈 11. Confusion Matrix

A confusion matrix was generated to analyze the relationship between actual and predicted ticket categories.

![Support Ticket Category Confusion Matrix](IT_Service_Ticket_Classification/outputs/visualizations/confusion_matrix.png)

The confusion matrix helps identify:

- Correctly classified tickets
- Frequently confused categories
- Categories where the model performs strongly
- Categories requiring further improvement

---

# 📊 12. Ticket Category Distribution

The category distribution was visualized to understand the number of tickets in each category.

![Support Ticket Category Distribution](IT_Service_Ticket_Classification/outputs/visualizations/category_distribution.png)

The dataset contains more Hardware and HR Support tickets compared with smaller categories such as Administrative rights and Internal Project.

This imbalance should be considered when interpreting model performance.

---

# 🧪 13. Example New Ticket Prediction

The trained model was tested using a new support ticket:

```text
I cannot login to my account and need access urgently
```

### Model Prediction

```text
Predicted Category: Access
```

The model correctly identified the example ticket as an **Access** issue based on the learned text patterns.

---

# 🎯 14. Prediction Confidence Example

The notebook also tested a new ticket:

```text
I am unable to access my account
```

The model predicted:

```text
Predicted Category: Access
Confidence: 78.98%
```

This demonstrates that the trained model can be used to classify previously unseen support-ticket text and provide a prediction probability.

---

# 🚨 15. Priority Classification

The original task specification includes three priority levels:

```text
High
Medium
Low
```

However, the dataset used in this project contains:

```text
Document
Topic_group
```

and does **not contain an original `Priority` label**.

Therefore, a supervised Machine Learning priority model was **not trained** in this implementation.

This is an important limitation of the current project because reliable priority prediction requires properly labeled historical priority data.

### Future Priority System

A future version can include a separate priority-labeled dataset containing:

```text
Ticket Text
Priority
```

and train another classification model to predict:

```text
High
Medium
Low
```

This would allow the project to perform both:

```text
Ticket Category Classification
+
Ticket Priority Classification
```

without creating artificial ground-truth labels.

---

# 💼 16. Business Use Case

Automated support ticket classification can help organizations improve their customer support operations.

### Faster Ticket Routing

Tickets can automatically be categorized and routed to the appropriate support team.

### Reduced Manual Work

Support employees can spend less time manually sorting incoming tickets.

### Faster Response

Automated classification can reduce the time required to process new tickets.

### Backlog Reduction

Large volumes of incoming support tickets can be processed more efficiently.

### Better Resource Allocation

Support teams can understand which categories generate the highest number of tickets and allocate resources accordingly.

### Improved Customer Experience

Faster and more accurate ticket routing can contribute to quicker issue resolution.

---

# 🔎 17. Key Project Findings

The project produced several important findings:

1. The dataset contained **47,837 support tickets**.
2. The tickets were classified into **8 service categories**.
3. TF-IDF successfully transformed support-ticket text into numerical features.
4. The model used **5,000 TF-IDF features**.
5. Logistic Regression achieved an overall accuracy of **85.48%**.
6. The weighted precision was **85.87%**.
7. The weighted recall was **85.48%**.
8. The weighted F1-score was **85.47%**.
9. Purchase was the strongest-performing category based on F1-score at **0.92**.
10. Administrative rights was more difficult for the model, with a recall of **0.62**.
11. The model successfully predicted a sample login-related ticket as **Access**.
12. The sample Access prediction had a confidence of **78.98%**.
13. Priority prediction was not trained because the dataset did not contain an original priority label.

---

# 📁 18. Project Structure

```text
support-ticket-classification/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   └── README.md
│
├── notebooks/
│   └── support_ticket_classification.ipynb
│
├── src/
│   └── support_ticket_classifier.py
│
├── outputs/
│   ├── cleaned_support_tickets.csv
│   ├── category_predictions.csv
│   └── category_model_evaluation.csv
│
└── visualizations/
    ├── category_distribution.png
    └── confusion_matrix.png
```

---

# 📂 19. Output Files

### `cleaned_support_tickets.csv`

Contains the cleaned support ticket dataset along with the generated `Clean_Text` column.

### `category_predictions.csv`

Contains actual and predicted categories for the testing dataset.

### `category_model_evaluation.csv`

Contains the final model evaluation metrics:

```text
Accuracy
Precision
Recall
F1 Score
```

---

# ▶️ 20. How to Run the Project

### Step 1 — Clone the Repository

```bash
git clone https://github.com/Arshiya-Projects/FUTURE_ML_02.git
```

### Step 2 — Open the Project

Open the project folder using VS Code, Jupyter Notebook, or Google Colab.

### Step 3 — Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Download the Dataset

Download the IT Service Ticket Classification Dataset from its original Kaggle source.

Place the dataset file in the `data/` folder or upload it to your Colab environment according to the notebook setup.

### Step 5 — Open the Notebook

```text
notebooks/support_ticket_classification.ipynb
```

### Step 6 — Run the Notebook

Execute the notebook cells in order.

The notebook performs:

- Data loading
- Data exploration
- Data cleaning
- Text preprocessing
- TF-IDF feature extraction
- Train-test splitting
- Logistic Regression training
- Prediction
- Model evaluation
- Confusion matrix generation
- New ticket prediction
- Output generation

---

# 📦 21. Requirements

The project uses the following Python libraries:

```text
pandas
numpy
matplotlib
seaborn
scikit-learn
nltk
jupyter
```

Install them using:

```bash
pip install -r requirements.txt
```

---

# 🚀 22. Future Improvements

The current implementation provides a strong baseline for support-ticket classification.

Future improvements could include:

- Compare Logistic Regression with Naive Bayes.
- Compare Logistic Regression with Linear SVM.
- Perform hyperparameter tuning.
- Handle class imbalance using appropriate techniques.
- Improve text preprocessing.
- Use word embeddings.
- Experiment with transformer-based NLP models.
- Add a properly labeled priority dataset.
- Train a separate High/Medium/Low priority classifier.
- Build a Streamlit web application.
- Deploy the model for real-time ticket classification.
- Add automated ticket routing.
- Add human review for low-confidence predictions.

---

# 🏆 23. Final Project Result

The Support Ticket Classification system successfully demonstrates an end-to-end NLP and Machine Learning workflow.

Using **TF-IDF feature extraction and Logistic Regression**, the model achieved:

| Performance Metric | Final Result |
|---|---:|
| **Accuracy** | **85.48%** |
| **Weighted Precision** | **85.87%** |
| **Weighted Recall** | **85.48%** |
| **Weighted F1-Score** | **85.47%** |

The model was trained on **38,269 tickets** and evaluated on **9,568 unseen tickets** across **8 support-ticket categories**.

The strongest category based on F1-score was **Purchase (0.92)**, while **Administrative rights (0.73)** was the most challenging category among the reported classes.

The system also successfully classified a new example ticket as **Access**, with a demonstrated prediction confidence of **78.98%** for the test example.

Overall, the project demonstrates how **Python, NLP, TF-IDF, and Machine Learning** can be combined to automate support-ticket categorization, reduce manual sorting, and support more efficient customer-service operations.

---

# 👩‍💻 Author

**Arshiya Chaudhary**

B.Sc. Data Science Student

### Skills Demonstrated

`Python` `Pandas` `NumPy` `NLP` `NLTK` `TF-IDF` `Scikit-learn` `Logistic Regression` `Machine Learning` `Text Classification` `Data Cleaning` `Model Evaluation` `Matplotlib` `Seaborn` `GitHub`

---

# ⭐ Project Tags

`data-science` `machine-learning` `nlp` `text-classification` `python` `scikit-learn` `nltk` `tfidf` `support-ticket-classification` `data-analysis` `customer-support` `classification`

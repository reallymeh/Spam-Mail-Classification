# Spam Email Classification


This project implements a spam email classifier using three machine learning models: Logistic Regression, SVM (SGDClassifier), and Random Forest. It processes email datasets, cleans text, vectorizes features with TF-IDF, trains the models with cross-validation, evaluates performance, and visualizes results with confusion matrices and label distributions.

The project supports two scenarios:
  Scenario 1: Uses the Ling-Spam dataset (2,893 emails) to demonstrate baseline performance.
  Scenario 2: Combines Ling-Spam and SpamAssassin (8,689 emails) providing larger and better distributed dataset

This project uses two public spam email datasets (included in the repository):
<br>
  ling_spam.csv: https://www.kaggle.com/datasets/mandygu/lingspam-dataset
<br>
  spam_assassin.csv:  https://www.kaggle.com/datasets/ganiyuolalekan/spam-assassin-email-classification-dataset?select=spam_assassin.csv

**Install dependencies via pip**
```
pip install numpy pandas matplotlib seaborn scikit-learn
```

**Usage**
Run the script
```
python csit312.py 
```
This defaults to Scenario 1 (Ling-Spam only).
<br>
Switch Scenarios: Open csit312.py 
<br>
In the main() function, edit the first two lines:
```
df = scenario_1() # comment this out
# df = scenario_2() # uncomment this to select combined dataset
```
Save and run csit312.py
<br>
**Output for Scenario 1**

```
(2893, 2)
Label distribution: label
0    2412
1     481
Name: count, dtype: int64
SVM Scores: 

Cross-validation accuracy scores: [0.99568035 0.99136069 0.99352052 0.99352052 0.98268398]
Mean cross-validation accuracy: 0.9914

Logistic Regression Scores: 

Cross-validation accuracy scores: [0.97408207 0.98056156 0.97840173 0.98056156 0.98051948]
Mean cross-validation accuracy: 0.9788

Random Forest Scores:

Cross-validation accuracy scores: [0.98056156 0.98488121 0.99136069 0.99352052 0.98917749]
Mean cross-validation accuracy: 0.9879

SVM Classification Report

              precision    recall  f1-score   support

         Ham       1.00      1.00      1.00       487
        Spam       1.00      0.98      0.99        92

    accuracy                           1.00       579
   macro avg       1.00      0.99      0.99       579
weighted avg       1.00      1.00      1.00       579

Logistic Regression Classification Report

              precision    recall  f1-score   support

         Ham       0.98      1.00      0.99       487
        Spam       1.00      0.91      0.95        92

    accuracy                           0.99       579
   macro avg       0.99      0.96      0.97       579
weighted avg       0.99      0.99      0.99       579

Random Forest Classification Report

              precision    recall  f1-score   support

         Ham       0.99      1.00      0.99       487
        Spam       1.00      0.92      0.96        92

    accuracy                           0.99       579
   macro avg       0.99      0.96      0.98       579
weighted avg       0.99      0.99      0.99       579
```


<img width="900" height="597" alt="image" src="https://github.com/user-attachments/assets/879ab771-4b00-4794-830f-5d94a228cb03" />

<img width="1793" height="493" alt="image" src="https://github.com/user-attachments/assets/c35d8a61-d0eb-4d87-b3ed-90ed46a387f1" />

**Output for Scenario 2**
```
Combined dataset shape: 8689 rows, 2 columns
Label distribution: label
0    6312
1    2377
Name: count, dtype: int64
SVM Scores: 

Cross-validation accuracy scores: [0.99352983 0.98920863 0.99208633 0.99352518 0.98992806]
Mean cross-validation accuracy: 0.9917

Logistic Regression Scores: 

Cross-validation accuracy scores: [0.9805895  0.98129496 0.97697842 0.98345324 0.97841727]
Mean cross-validation accuracy: 0.9801

Random Forest Scores:

Cross-validation accuracy scores: [0.9899353  0.98920863 0.98776978 0.98848921 0.98561151]
Mean cross-validation accuracy: 0.9882

SVM Classification Report

              precision    recall  f1-score   support

         Ham       0.99      1.00      1.00      1281
        Spam       1.00      0.98      0.99       457

    accuracy                           0.99      1738
   macro avg       0.99      0.99      0.99      1738
weighted avg       0.99      0.99      0.99      1738

Logistic Regression Classification Report

              precision    recall  f1-score   support

         Ham       0.99      1.00      0.99      1281
        Spam       1.00      0.96      0.98       457

    accuracy                           0.99      1738
   macro avg       0.99      0.98      0.98      1738
weighted avg       0.99      0.99      0.99      1738

Random Forest Classification Report

              precision    recall  f1-score   support

         Ham       0.99      1.00      0.99      1281
        Spam       1.00      0.97      0.98       457

    accuracy                           0.99      1738
   macro avg       0.99      0.98      0.99      1738
weighted avg       0.99      0.99      0.99      1738
```

<img width="893" height="595" alt="image" src="https://github.com/user-attachments/assets/c3fc74b6-39bb-42bc-bdbb-22b1f73f322a" />

<img width="1795" height="492" alt="image" src="https://github.com/user-attachments/assets/0a370e8e-bdec-438c-91c8-676f8eed73bc" />






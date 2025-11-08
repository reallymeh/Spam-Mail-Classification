import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, cross_val_score, learning_curve
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
from sklearn.model_selection import learning_curve

"""
Increase data set size from 2893 to 8696 rows , to evaluate rf underperformance
"""
def scenario_1():
    spam_mail_datasets = ["ling_spam.csv"]
    df_ling_spam = pd.read_csv('ling_spam.csv', delimiter=',')
    df_ling_spam.dataframeName = 'ling_spam.csv'

    df_ling_spam['text'] = df_ling_spam['subject'].fillna('') + ' ' + df_ling_spam['message'].fillna('')
    # keep col text and label
    df_ling_spam = df_ling_spam[['text', 'label']]

    df = df_ling_spam
    df.dataframeName = 'ling_spam.csv'
    print(df.shape)
    return df

def scenario_2():
    spam_mail_datasets = ["ling_spam.csv", "spam_assassin.csv"]

    df_ling_spam = pd.read_csv('ling_spam.csv', delimiter=',')
    df_ling_spam.dataframeName = 'ling_spam.csv'

    df_ling_spam['text'] = df_ling_spam['subject'].fillna('') + ' ' + df_ling_spam['message'].fillna('')
    # keep col text and label
    df_ling_spam = df_ling_spam[['text', 'label']]

    df_sa = pd.read_csv('spam_assassin.csv')
    df_sa.dataframeName = 'spam_assassin.csv'
    df_sa = df_sa.rename(columns={'target': 'label'})

    df_sa = df_sa[['text', 'label']]

    # Combine datasets
    df = pd.concat([df_ling_spam, df_sa], ignore_index=True)
    nRow_combined, nCol_combined = df.shape
    df.dataframeName = 'combined_dataset.csv'

    print(f"Combined dataset shape: {nRow_combined} rows, {nCol_combined} columns")

    return df

def clean_text(text):
    if pd.isna(text):
        return ''

    # Lowercase
    text = text.lower()

    # Remove non-alphanumeric (except spaces)
    text = re.sub(r'[^a-z0-9\s]', ' ', text)

    # Normalize spaces
    text = re.sub(r'\s+', ' ', text).strip()

    return text

def plot_distribution(df):
    # Plotting
    plt.figure(figsize=(9, 6))
    plt.pie(df['label'].value_counts(), labels=['Ham', 'Spam'], autopct='%1.1f%%', startangle=140, textprops={'fontsize': 16, 'weight': 'bold'})
    plt.title('Distribution of Spam and Ham Emails')
    plt.axis('equal')
    plt.show()

def train_models(v_subject_message, label):
    """
    data set is split into training and test (80%, 20% ratio)
    random_state is a seed, makes sure that each data set split will have the same data
    can be set to None to introduce variance
    """

    input_train, input_test, label_train, label_test = train_test_split(
    v_subject_message, label, test_size = 0.20, random_state=1 )

    lr_model = LogisticRegression(random_state=1)
    svm_model = SGDClassifier(loss='hinge', random_state=1)
    rf_model = RandomForestClassifier(class_weight='balanced', n_estimators=100, random_state=1)

    # Perform 5-fold cross-validation
    svm_scores = cross_val_score(svm_model, input_train, label_train, cv=5)
    print("SVM Scores: \n")
    print(f"Cross-validation accuracy scores: {svm_scores}")
    print(f"Mean cross-validation accuracy: {svm_scores.mean():.4f}")

    lr_scores = cross_val_score(lr_model, input_train, label_train, cv=5)
    print("\nLogistic Regression Scores: \n")
    print(f"Cross-validation accuracy scores: {lr_scores}")
    print(f"Mean cross-validation accuracy: {lr_scores.mean():.4f}")

    rf_scores = cross_val_score(rf_model, input_train, label_train, cv=5)
    print("\nRandom Forest Scores:\n")
    print(f"Cross-validation accuracy scores: {rf_scores}")
    print(f"Mean cross-validation accuracy: {rf_scores.mean():.4f}\n")

    # Fit the model on the full training data
    lr_model.fit(input_train,label_train)
    svm_model.fit(input_train, label_train)
    rf_model.fit(input_train, label_train)

    return lr_model, svm_model, rf_model, input_test, label_test

def evaluate_models(lr_model, svm_model, rf_model, input_test, label_test):
    # evaluate model
    print("SVM Classification Report\n")
    svm_p = svm_model.predict(input_test)
    print(classification_report(label_test, svm_p, target_names=['Ham','Spam']))

    print("Logistic Regression Classification Report\n")
    lr_p = lr_model.predict(input_test)
    print(classification_report(label_test, lr_p, target_names=['Ham','Spam']))

    print("Random Forest Classification Report\n")
    rf_p = rf_model.predict(input_test)
    print(classification_report(label_test, rf_p, target_names=['Ham','Spam']))

    return lr_p, svm_p, rf_p

def show_confusion_matrix(models, label_test):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for idx, (model_name, (model, predictions)) in enumerate(models.items()):
        cm = confusion_matrix(label_test, predictions)

        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=['Ham', 'Spam'],
            yticklabels=['Ham', 'Spam'],
            ax=axes[idx],
            cbar=False,
            annot_kws={'size': 12, 'weight': 'bold'}
        )

        acc_val = accuracy_score(label_test, predictions)

        axes[idx].set_title(
            f'{model_name}\nAccuracy: {acc_val:.4f}',
            fontsize=12,
            fontweight='bold',
            pad=12
        )
        axes[idx].set_xlabel('Predicted', fontsize=11)
        axes[idx].set_ylabel('Actual', fontsize=11)

    fig.suptitle("Confusion Matrices", fontsize=14, fontweight='bold', y=1.05)
    plt.tight_layout()
    plt.show()


def main():
    df = scenario_1()
    # df = scenario_2()
    df['text'] = df['text'].apply(clean_text)

    """
    vectorizer transforms text into array of numbers for processing
    max_features -> unique words (set higher as data is not clean)
    """
    v = TfidfVectorizer(max_features=5000)
    v_subject_message = v.fit_transform(df['text'])  
    label = df['label']

    print(f"Label distribution: {pd.Series(label).value_counts()}")  # Check balance

    df['label'].value_counts()

    plot_distribution(df)

    lr_model, svm_model, rf_model, input_test, label_test = train_models(v_subject_message, label)

    lr_p, svm_p, rf_p = evaluate_models(lr_model, svm_model, rf_model, input_test, label_test)

    #Confusion matrix
    models = {
    'Logistic Regression': (lr_model, lr_p),
    'SVM (SGD)':           (svm_model, svm_p),
    'Random Forest':       (rf_model, rf_p)
    }   

    show_confusion_matrix(models, label_test)

if __name__  == "__main__":
   main()
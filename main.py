
import csv
import re
import math
import random
from collections import Counter


# 1. LOAD DATASET

def load_dataset(filename):
    emails = []

    with open(filename, "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            emails.append({
                "text": row["text"],
                "label": row["label"].lower()
            })

    return emails


# 2. TEXT PREPROCESSING

def tokenize(text):
    words = re.findall(r"\b[a-zA-Z]+\b", text.lower())
    return words


# 3. NAIVE BAYES CLASSIFIER

class SpamClassifier:

    def __init__(self):
        self.word_counts = {
            "spam": Counter(),
            "ham": Counter()
        }

        self.class_counts = Counter()
        self.vocabulary = set()
        self.total_emails = 0

    def train(self, training_data):

        for email in training_data:

            label = email["label"]
            words = tokenize(email["text"])

            self.class_counts[label] += 1
            self.total_emails += 1

            self.word_counts[label].update(words)
            self.vocabulary.update(words)

    # 4. CALCULATE POSTERIOR PROBABILITY

    def predict(self, text):

        words = tokenize(text)
        vocabulary_size = len(self.vocabulary)

        scores = {}

        for label in ["spam", "ham"]:

            prior = (
                self.class_counts[label] / self.total_emails
            )

            score = math.log(prior)

            total_words = sum(
                self.word_counts[label].values()
            )

            # Laplace smoothing
            denominator = total_words + vocabulary_size + 1

            for word in words:

                word_frequency = self.word_counts[label][word]

                likelihood = (
                    word_frequency + 1
                ) / denominator

                score += math.log(likelihood)

            scores[label] = score

        prediction = max(scores, key=scores.get)

        max_score = max(scores.values())

        probabilities = {
            label: math.exp(score - max_score)
            for label, score in scores.items()
        }

        total = sum(probabilities.values())

        probabilities = {
            label: value / total
            for label, value in probabilities.items()
        }

        return prediction, probabilities


# 5. SPLIT DATASET

def split_data(data):

    random.seed(42)
    random.shuffle(data)

    split_point = int(len(data) * 0.8)

    training_data = data[:split_point]
    testing_data = data[split_point:]

    return training_data, testing_data


# 6. MODEL EVALUATION

def evaluate_model(classifier, testing_data):

    correct = 0

    confusion_matrix = {
        "spam": {"spam": 0, "ham": 0},
        "ham": {"spam": 0, "ham": 0}
    }

    for email in testing_data:

        actual = email["label"]

        predicted, _ = classifier.predict(
            email["text"]
        )

        confusion_matrix[actual][predicted] += 1

        if actual == predicted:
            correct += 1

    accuracy = (correct / len(testing_data)) * 100

    print("\n========== MODEL EVALUATION ==========")

    print(f"Accuracy: {accuracy:.2f}%")

    print("\nConfusion Matrix:")
    print("                 Predicted Spam  Predicted Ham")

    for actual in ["spam", "ham"]:

        print(
            f"Actual {actual:5}       "
            f"{confusion_matrix[actual]['spam']:5}          "
            f"{confusion_matrix[actual]['ham']:5}"
        )


# 7. COMMAND LINE INTERFACE

def email_interface(classifier):

    print("\n====================================")
    print("       SMART SPAM SHIELD")
    print("====================================")

    print("Enter an email to check.")
    print("Type 'exit' to close the program.")

    while True:

        email_text = input("\nEnter Email: ")

        if email_text.lower() == "exit":
            print("Thank you for using Smart Spam Shield!")
            break

        if not email_text.strip():
            print("Please enter some email text.")
            continue

        prediction, probabilities = classifier.predict(
            email_text
        )

        print("\nClassification Result:")

        if prediction == "spam":
            print("WARNING: This email is SPAM!")
        else:
            print("This email is HAM (Normal Email).")

        print(
            f"Spam Probability: "
            f"{probabilities['spam'] * 100:.2f}%"
        )

        print(
            f"Ham Probability: "
            f"{probabilities['ham'] * 100:.2f}%"
        )


# 8. MAIN PROGRAM

def main():

    print("Loading Email Dataset...")

    data = load_dataset("emails.csv")

    training_data, testing_data = split_data(data)

    print("Training Naive Bayes Classifier...")

    classifier = SpamClassifier()
    classifier.train(training_data)

    print("Training Completed Successfully!")

    print(f"Total Emails: {len(data)}")
    print(f"Training Emails: {len(training_data)}")
    print(f"Testing Emails: {len(testing_data)}")

    evaluate_model(classifier, testing_data)

    email_interface(classifier)


if __name__ == "__main__":
    main()

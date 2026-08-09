"""
Debug script to test individual model predictions
"""
from spam_detector_ai.prediction.predict import SpamDetector, VotingSpamDetector
from spam_detector_ai.classifiers.classifier_types import ClassifierType
from spam_detector_ai.loading_and_processing.preprocessor import Preprocessor

# Test message
test_message = "Can you send me the notes for today's class?"

print(f"Testing message: '{test_message}'\n")
print("=" * 70)

# Test individual models
print("\n1. INDIVIDUAL MODEL PREDICTIONS:")
print("-" * 70)

models = [
    ("Naive Bayes", ClassifierType.NAIVE_BAYES),
    ("Random Forest", ClassifierType.RANDOM_FOREST),
    ("SVM", ClassifierType.SVM),
    ("Logistic Regression", ClassifierType.LOGISTIC_REGRESSION),
    ("XGB", ClassifierType.XGB)
]

for name, model_type in models:
    try:
        detector = SpamDetector(model_type=model_type)
        is_spam = detector.is_spam(test_message)
        prediction = detector.test_is_spam(test_message)
        print(f"{name:20s}: {'SPAM' if is_spam else 'HAM':4s} (raw: {prediction})")
    except Exception as e:
        print(f"{name:20s}: ERROR - {e}")

# Test preprocessing
print("\n2. PREPROCESSED TEXT:")
print("-" * 70)
preprocessor = Preprocessor()
processed = preprocessor.preprocess_text(test_message)
print(f"Original:  {test_message}")
print(f"Processed: {processed}")

# Test voting detector
print("\n3. VOTING DETECTOR:")
print("-" * 70)
voting_detector = VotingSpamDetector()
result = voting_detector.is_spam(test_message)
print(f"\nFinal Result: {'SPAM' if result else 'HAM'}")


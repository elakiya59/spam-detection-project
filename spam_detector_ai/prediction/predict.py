# spam_detector_ai/prediction/predict.py
"""
Author: Adams P. David
Contact: https://adamspierredavid.com/contact/
Date Written: 2023-06-12
"""

import os
import re

from spam_detector_ai.classifiers.classifier_types import ClassifierType
from spam_detector_ai.classifiers.logistic_regression_classifier import LogisticRegressionSpamClassifier
from spam_detector_ai.classifiers.naive_bayes_classifier import NaiveBayesClassifier
from spam_detector_ai.classifiers.random_forest_classifier import RandomForestSpamClassifier
from spam_detector_ai.classifiers.svm_classifier import SVMClassifier
from spam_detector_ai.classifiers.xgb_classifier_disabled import XGBSpamClassifier
from spam_detector_ai.loading_and_processing.preprocessor import Preprocessor
from spam_detector_ai.prediction.performance import ModelAccuracy


def get_model_path(model_type):
    # Determine the directory of this file
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # Assuming the spam_detector_ai directory is one level up from the current directory
    base_dir = os.path.dirname(current_dir)

    # Define the relative paths for each model type using a dictionary
    paths_map = {
        ClassifierType.NAIVE_BAYES: (
            'models/bayes/naive_bayes_model.joblib',
            'models/bayes/naive_bayes_vectoriser.joblib'
        ),
        ClassifierType.RANDOM_FOREST: (
            'models/random_forest/random_forest_model.joblib',
            'models/random_forest/random_forest_vectoriser.joblib'
        ),
        ClassifierType.SVM: (
            'models/svm/svm_model.joblib',
            'models/svm/svm_vectoriser.joblib'
        ),
        ClassifierType.XGB: (
            'models/xgb/xgb_model.joblib',
            'models/xgb/xgb_vectoriser.joblib'
        ),
        ClassifierType.LOGISTIC_REGRESSION: (
            'models/logistic_regression/logistic_regression_model.joblib',
            'models/logistic_regression/logistic_regression_vectoriser.joblib'
        )
    }

    relative_path_model, relative_path_vectoriser = paths_map.get(model_type)

    if relative_path_model and relative_path_vectoriser:
        # Construct the absolute paths by joining the base directory with the relative paths
        absolute_path_model = os.path.join(base_dir, relative_path_model)
        absolute_path_vectoriser = os.path.join(base_dir, relative_path_vectoriser)
        return absolute_path_model, absolute_path_vectoriser
    else:
        raise ValueError(f"Invalid model type: {model_type}")


class SpamDetector:
    """This class is used to detect whether a message is spam or not spam."""

    def __init__(self, model_type=ClassifierType.NAIVE_BAYES):
        classifier_map = {
            ClassifierType.NAIVE_BAYES.value: NaiveBayesClassifier(),
            ClassifierType.RANDOM_FOREST.value: RandomForestSpamClassifier(),
            ClassifierType.SVM.value: SVMClassifier(),
            ClassifierType.XGB.value: XGBSpamClassifier(),
            ClassifierType.LOGISTIC_REGRESSION.value: LogisticRegressionSpamClassifier(),
        }
        classifier = classifier_map.get(model_type.value)
        if not classifier:
            raise ValueError(f"Invalid model type: {model_type}")

        self.model = classifier
        model_path, vectoriser_path = get_model_path(model_type)
        self.model.load_model(model_path, vectoriser_path)
        self.processor = Preprocessor()

    def is_spam(self, message_):
        # Preprocess the message
        processed_message = self.processor.preprocess_text(message_)

        # Vectorize the preprocessed message
        vectorized_message = self.model.vectoriser.transform([processed_message]).toarray()

        # Make prediction
        prediction = self.model.classifier.predict(vectorized_message)

        # Return True if spam, False if not spam
        return prediction[0] == 'spam'

    def test_is_spam(self, message_):
        processed_message = self.processor.preprocess_text(message_)

        # Vectorize the preprocessed message
        vectorized_message = self.model.vectoriser.transform([processed_message]).toarray()

        # Make prediction
        prediction = self.model.classifier.predict(vectorized_message)

        # Return True if spam, False if not spam
        return prediction[0]


class VotingSpamDetector:
    """This class is used to detect whether a message is spam
    or not spam using majority voting of multiple spam detectors models."""

    def __init__(self):
        total_accuracy = ModelAccuracy.total_accuracy()
        self.detectors = [
            (SpamDetector(model_type=ClassifierType.NAIVE_BAYES), ModelAccuracy.NAIVE_BAYES / total_accuracy),
            (SpamDetector(model_type=ClassifierType.RANDOM_FOREST), ModelAccuracy.RANDOM_FOREST / total_accuracy),
            (SpamDetector(model_type=ClassifierType.SVM), ModelAccuracy.SVM / total_accuracy),
            (SpamDetector(model_type=ClassifierType.LOGISTIC_REGRESSION), ModelAccuracy.LOGISTIC_REG / total_accuracy),
            (SpamDetector(model_type=ClassifierType.XGB), ModelAccuracy.XGB / total_accuracy)
        ]
        # Rule-based spam patterns as fallback when models fail
        self.spam_patterns = [
            # Prize/Win/Lottery patterns
            r'\b(you\s*(have\s*)?won|u\s*(have\s*)?won|won)\b.*\b(lottery|lucky draw)\b',
            r'\b(congratulations|congrats)\b.*\b(won|winner|prize|reward|lottery|lucky draw)\b',
            r'\b(you.*won|you.*winner|you.*selected|you.*chosen)\b.*\b(prize|reward|cash|money|million|thousand)\b',
            r'\b(won|winner).*\b(₹|USD|\$|€|£).*\d+',
            r'\b(you.*won|you.*winner).*\b(click|link|claim)\b',
            r'\b(lucky draw|lottery|prize).*\b(claim|click|win)\b',
            r'\b(win|won).*\b(rewards|prize).*\b(instantly|now|click)\b',
            r'\b(chosen|selected).*\b(lucky draw|lottery|prize).*\b(claim|click)\b',
            
            # Free offers and gifts
            r'\b(free|claim|claim now|act now|urgent|limited time)\b.*\b(money|cash|prize|reward|gift|offer)\b',
            r'\b(selected|chosen).*\b(free|iPhone|phone|gift|prize)\b',
            r'\b(free.*iPhone|free.*phone|free.*gift).*\b(claim|click|get)\b',
            r'\b(limited offer|buy.*get.*free).*\b(click|order|now)\b',
            r'\b(buy\s+\d+\s+get\s+\d+\s+free)\b',
            r'\b(limited.*offer).*\b(click|order|buy)\b',
            
            # Click/Claim/Link patterns
            r'\b(click here|click now|click.*link|click.*to).*\b(claim|receive|win|collect|unlock|order)\b',
            r'\b(click|link).*\b(to claim|to receive|to win|to collect|to unlock|to order)\b',
            r'\b(click.*link|click.*here|click.*now).*\b(claim|win|reward|prize)\b',
            r'\b(click|link).*\b(claim|claim now|claim fast)\b',
            r'\b(claim|claim now|claim fast).*\b(click|link)\b',
            
            # Money-making schemes
            r'\b(earn|make|get).*(₹|USD|\$|€|£).*(per day|per month|daily|monthly)\b',
            r'\b(earn|make|get).*\b(₹|USD|\$|€|£).*\d+.*(per day|per month|daily|monthly|from home)\b',
            r'\b(register|sign up|apply|click).*\b(now|today|immediately|fast)\b.*\b(earn|money|cash|income)\b',
            r'\b(earn|make|get).*\b(money|cash|income).*\b(register|sign up|apply|click)\b',
            
            # Large monetary amounts
            r'\b(₹|USD|\$|€|£).*\b(000|million|lakh|crore|50,?000|10,?000|1,?00,?000)\b',
            r'\b(₹|USD|\$|€|£)\s*\d+[,\d]*\s*(000|million|lakh|crore)\b',
            
            # Bank/ATM/Financial scams
            r'\b(ATM|atm).*\b(card|account).*\b(blocked|suspended|locked)\b',
            r'\b(card|account).*\b(blocked|suspended|locked).*\b(click|unlock|immediately)\b',
            r'\b(urgent|update).*\b(bank|KYC|kyc|account).*\b(will be closed|blocked|suspended)\b',
            r'\b(bank|account|KYC|kyc).*\b(update|verify|urgent).*\b(will be closed|blocked)\b',
            
            # Loan/Financial offers
            r'\b(instant|quick|fast).*\b(loan|approval|approved).*\b(within|minutes|apply)\b',
            r'\b(loan|approval).*\b(approved|instant|quick).*\b(within.*minutes|apply.*now)\b',
            r'\b(get|apply).*\b(instant|quick).*\b(loan|approval)\b',
            
            # Parcel/Delivery scams
            r'\b(parcel|package|delivery).*\b(waiting|pending).*\b(pay|release|unlock)\b',
            r'\b(pay|payment).*\b(to release|to unlock|for delivery).*\b(parcel|package)\b',
            
            # Shortlisted/Selected patterns
            r'\b(shortlisted|selected|chosen).*\b(for.*reward|for.*prize|to claim|to receive)\b',
            r'\b(phone number|number).*\b(won|lucky draw)\b',
            r'\b(won.*lucky draw|won.*lottery|won.*prize).*\b(worth|value|amount)\b',
        ]
        
        # Rule-based legitimate message patterns to override false positives
        self.legitimate_patterns = [
            r'\b(can you|could you|please).*\b(send|share|give).*\b(notes|class|lecture|assignment|homework)\b',
            r'\b(meeting|lab session|class|lecture).*\b(tomorrow|today|when|what time)\b',
            r'\b(did you|have you).*\b(reach|arrive|get|submit|finish|complete)\b',
            r'\b(call me|text me|message me).*\b(when|if).*\b(free|available|convenient)\b',
            r'\b(will|going to).*\b(submit|send|finish|complete).*\b(assignment|homework|project|document)\b',
            r'\b(let\'?s|shall we).*\b(go|meet|have).*\b(lunch|dinner|coffee|meeting)\b',
            r'\b(please|kindly).*\b(check|see|look).*\b(email|message|document|file)\b',
            r'\b(will|going to).*\b(be|arrive).*\b(late|early|on time)\b',
            r'\b(what time|when).*\b(is|will).*\b(meeting|class|lecture|session)\b',
            r'\b(send|share|forward).*\b(file|document|notes).*\b(when|if|after).*\b(get|have|finish)\b',
            # Casual conversation patterns
            r'^(hi|hey|hello|hey there|hi there)\s+[a-z]+\s+(what|how|where|when)',
            r'\b(what|how|where|when)\s+(are|is)\s+(you|u|they|we)\s+(doing|going|up|at)\b',
            r'\b(what|how|where|when)\s+(are|is)\s+(you|u|they|we)\b',
            r'\b(how|what)\s+(are|is)\s+(you|u)\s+(doing|feeling|going)\b',
            r'^(hi|hey|hello)\s+[a-z]+',
            r'\b(how|what)\s+(are|is)\s+(things|life|it|everything)\b',
        ]

    def _check_spam_patterns(self, message):
        """Check for obvious spam patterns using rule-based detection."""
        message_lower = message.lower()
        for pattern in self.spam_patterns:
            if re.search(pattern, message_lower, re.IGNORECASE):
                return True
        return False
    
    def _check_legitimate_patterns(self, message):
        """Check for obvious legitimate message patterns to override false positives."""
        message_lower = message.lower()
        for pattern in self.legitimate_patterns:
            if re.search(pattern, message_lower, re.IGNORECASE):
                return True
        return False

    def is_spam(self, message_):
        total_weight = sum(weight for _, weight in self.detectors)
        votes = [(detector.is_spam(message_), weight) for detector, weight in self.detectors]
        weighted_spam_score = sum(vote * weight for vote, weight in votes)
        
        # Count spam votes
        spam_votes = sum(1 for vote, _ in votes if vote)
        total_votes = len(votes)
        
        # Balanced decision logic to reduce both false positives and false negatives:
        # 1. Check for obvious legitimate patterns first (override model votes for false positives)
        # 2. Check for obvious spam patterns (override model votes for false negatives)
        # 3. Strong consensus (4+ votes): Always mark as spam
        # 4. Moderate consensus (3 votes) + weighted score > 0.65: Mark as spam (increased to 65% for better precision)
        # 5. Otherwise: Mark as ham
        
        # Calculate threshold (used for display and decision)
        weighted_threshold = total_weight * 0.65  # 65% threshold for moderate consensus (increased from 60%)
        
        # First, check for obvious legitimate patterns to prevent false positives
        if self._check_legitimate_patterns(message_):
            is_spam_result = False
            reason = "Rule-based override (obvious legitimate message pattern)"
        # Then, check for obvious spam patterns to catch false negatives
        elif self._check_spam_patterns(message_):
            is_spam_result = True
            reason = "Rule-based detection (obvious spam pattern detected)"
        else:
            strong_consensus = spam_votes >= 4
            moderate_consensus = spam_votes == 3
            
            if strong_consensus:
                is_spam_result = True
                reason = "Strong consensus (4+ models)"
            elif moderate_consensus and weighted_spam_score > weighted_threshold:
                is_spam_result = True
                reason = "Moderate consensus (3 models) + weighted score"
            else:
                is_spam_result = False
                if spam_votes < 3:
                    reason = f"Insufficient consensus ({spam_votes}/{total_votes} votes)"
                else:
                    reason = f"Weighted score below threshold ({weighted_spam_score:.4f} <= {weighted_threshold/total_weight:.2f})"

        # Interpret and display the voting results
        vote_descriptions = [f"{'Spam' if vote else 'Ham'} (Weight: {weight:.4f})" for vote, weight in votes]
        threshold_display = weighted_threshold / total_weight if total_weight > 0 else 0.5
        decision = "Spam" if is_spam_result else "Ham"
        print(f"Votes: {vote_descriptions}")
        print(f"Weighted Spam Score: {weighted_spam_score:.4f} (Threshold: {threshold_display:.2f})")
        print(f"Spam Votes: {spam_votes}/{total_votes}, Decision: {decision} ({reason})")

        return is_spam_result


if __name__ == "__main__":
    voting_detector = VotingSpamDetector()

    message_1 = "Hello!"
    print("Message 1 -> Is spam:", voting_detector.is_spam(message_1), f"Expected: True")
    message_2 = (f"Hi, I noticed your website hasn't embraced AI capabilities yet. Would you be interested in a "
                 f"suggestion I have?")
    print("Message 2 -> Is spam:", voting_detector.is_spam(message_2), f"Expected: True")
    message_3 = (f"Developed by a Construction Specific CPA Firm, TimeSuite is the worlds most advanced Construction "
                 f"Software. TimeSuite is next generation. Advanced because it’s intuitive, comprehensive and "
                 f"dynamic. Advanced because it’s has a relational architecture (no modular subsystems/no modules). "
                 f"Web, desktop and mobile interfaces to a single database. One system, 3 comprehensive interfaces. "
                 f"Project Management, Accounting, Scheduling, Estimating, On-Screen Take Off, PDF Viewer, "
                 f"CAD Drawing Layering, Geo Timecards, CRM, Task Management, Resource Management, Banking System "
                 f"Integration, Text Messaging, Email, Calendar, Form Creation, Property Management, "
                 f"RFQs/Bid Packages, Outlook and Google email and calendar integrations and more. Fully automated "
                 f"percentage of completion method of accounting with a full job schedule that always ties to the "
                 f"income statement. Gain access to a live fully functional demo at TimeSuite.com.")
    print("Message 3 -> Is spam:", voting_detector.is_spam(message_3), f"Expected: True")
    message_4 = (f"Bonsoir mwen se Haitian mwen bezwen pran seminaire sou profesyon siw fè please retounenm poum pran "
                 f"kontak avem mesi.")
    print("Message 4 -> Is spam:", voting_detector.is_spam(message_4), f"Expected: False")
    message_5 = (f"subject: Want a birthday shoot for my little brother and I. I am one of Jeff and Germina's"
                 f"friends and Germina' friends they give me your website and our birthday is on the 21st of "
                 f"February please lemme know.")
    print("Message 5 -> Is spam:", voting_detector.is_spam(message_5), f"Expected: False")
    message_6 = f"Hello, I went to your blog and I really like your article. Thanks for doing such a great job."
    print("Message 6 -> Is spam:", voting_detector.is_spam(message_6), f"Expected: False")
    message_7 = f"Hi, when I tried browsing through your article, I found a few broken links. Please fix them."
    print("Message 7 -> Is spam:", voting_detector.is_spam(message_7), f"Expected: False")
# ------------------ USER INPUT MODE ------------------
print("\n✅ Model Loaded Successfully!")
print("Type a message to check if it's Spam or Ham.")
print("Type 'exit' to stop.\n")

while True:
    user_message = input("\nEnter a message: ")

    if user_message.lower() == "exit":
        print("👋 Exiting Spam Detector...")
        break

    voting_detector = VotingSpamDetector()
    is_spam = voting_detector.is_spam(user_message)

    if is_spam:
        print("🔴 Prediction: SPAM")
    else:
        print("🟢 Prediction: HAM")

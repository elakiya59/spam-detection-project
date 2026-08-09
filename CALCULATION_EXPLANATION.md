# How Weighted Spam Score and Threshold are Calculated

## Step 1: Model Accuracies (from `performance.py`)

```python
NAIVE_BAYES = 0.8679      # 86.79% accuracy
RANDOM_FOREST = 0.9750    # 97.50% accuracy
SVM = 0.9774              # 97.74% accuracy
LOGISTIC_REG = 0.9708     # 97.08% accuracy
XGB = 0.9711              # 97.11% accuracy

Total Accuracy = 0.8679 + 0.9750 + 0.9774 + 0.9708 + 0.9711 = 4.7622
```

## Step 2: Calculate Weights (in `predict.py` line 113-119)

Each model's weight = (Model Accuracy) / (Total Accuracy)

```python
Naive Bayes Weight      = 0.8679 / 4.7622 = 0.1822
Random Forest Weight    = 0.9750 / 4.7622 = 0.2047
SVM Weight             = 0.9774 / 4.7622 = 0.2052
Logistic Regression Weight = 0.9708 / 4.7622 = 0.2039
XGB Weight             = 0.9711 / 4.7622 = 0.2039

Total Weight = 0.1822 + 0.2047 + 0.2052 + 0.2039 + 0.2039 = 1.0000 (approximately)
```

## Step 3: Get Votes from Each Model (line 217)

For your example message: "Please check your email for the document."

```python
votes = [
    (False, 0.1822),  # Naive Bayes: HAM
    (False, 0.2047),  # Random Forest: HAM
    (True,  0.2052),  # SVM: SPAM
    (True,  0.2039),  # Logistic Regression: SPAM
    (False, 0.2039)   # XGB: HAM
]
```

## Step 4: Calculate Weighted Spam Score (line 218)

**Weighted Spam Score = Sum of weights for models that voted SPAM**

```python
weighted_spam_score = sum(vote * weight for vote, weight in votes)
                    = (False * 0.1822) + (False * 0.2047) + (True * 0.2052) + (True * 0.2039) + (False * 0.2039)
                    = 0 + 0 + 0.2052 + 0.2039 + 0
                    = 0.4091
```

**Explanation:**
- Only models that vote SPAM (True) contribute their weight
- SVM (0.2052) + Logistic Regression (0.2039) = 0.4091
- This means 40.91% of the total weighted vote is for SPAM

## Step 5: Calculate Threshold (line 232)

**Threshold = Total Weight × 0.65 (65%)**

```python
weighted_threshold = total_weight * 0.65
                   = 1.0000 * 0.65
                   = 0.65
```

**For display purposes (line 261):**
```python
threshold_display = weighted_threshold / total_weight
                  = 0.65 / 1.0000
                  = 0.65
```

## Step 6: Count Spam Votes (line 221)

```python
spam_votes = sum(1 for vote, _ in votes if vote)
           = 2  # SVM and Logistic Regression voted SPAM
total_votes = 5
```

## Step 7: Decision Logic

1. **Check legitimate patterns first** (line 235)
   - If matched → HAM (regardless of model votes)

2. **Check spam patterns** (line 239)
   - If matched → SPAM (regardless of model votes)

3. **Model voting** (line 242-257):
   - **Strong consensus (4+ votes)**: Always SPAM
   - **Moderate consensus (3 votes)**: SPAM if `weighted_spam_score > weighted_threshold`
   - **Otherwise**: HAM

## Your Example Breakdown

```
Message: "Please check your email for the document."

Votes:
- Naive Bayes: HAM (Weight: 0.1822)
- Random Forest: HAM (Weight: 0.2047)
- SVM: SPAM (Weight: 0.2052)          ← SPAM vote
- Logistic Regression: SPAM (Weight: 0.2039)  ← SPAM vote
- XGB: HAM (Weight: 0.2039)

Weighted Spam Score = 0.2052 + 0.2039 = 0.4091
Threshold = 0.65
Spam Votes = 2/5

Since weighted_spam_score (0.4091) < threshold (0.65) AND spam_votes (2) < 3:
→ Decision: HAM

BUT, the message matched a legitimate pattern:
"Please check your email for the document" matches:
r'\b(please|kindly).*\b(check|see|look).*\b(email|message|document|file)\b'

So it's classified as HAM with reason: "Rule-based override (obvious legitimate message pattern)"
```

## Code Locations

- **Model Accuracies**: `spam_detector_ai/prediction/performance.py` (lines 4-8)
- **Weight Calculation**: `spam_detector_ai/prediction/predict.py` (lines 113-119)
- **Weighted Score Calculation**: `spam_detector_ai/prediction/predict.py` (line 218)
- **Threshold Calculation**: `spam_detector_ai/prediction/predict.py` (line 232)
- **Display Logic**: `spam_detector_ai/prediction/predict.py` (lines 259-264)






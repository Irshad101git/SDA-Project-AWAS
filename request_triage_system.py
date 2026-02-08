"""
Intelligent Request Routing and Task Assignment Module

This module implements a machine learning-based system for classifying requests
and assigning them to appropriate agents.
"""

import os
import pickle
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


# ============================================================================
# TRAINING DATA
# ============================================================================

TRAINING_REQUESTS = [
    "I want to apply for leave",
    "Schedule a meeting with advisor",
    "Send my transcript",
    "Complaint about fee issue",
    "Book classroom for seminar"
]

TRAINING_LABELS = [
    "Leave_Request",
    "Scheduling",
    "Document_Request",
    "Complaint",
    "Scheduling"
]


# ============================================================================
# CATEGORY TO AGENT MAPPING
# ============================================================================

CATEGORY_TO_AGENT = {
    "Leave_Request": "HR_Agent",
    "Scheduling": "Scheduling_Agent",
    "Document_Request": "Document_Agent",
    "Complaint": "Support_Agent"
}

DEFAULT_AGENT = "General_Agent"


# ============================================================================
# MODEL PATHS
# ============================================================================

MODEL_PATH = "model.pkl"
VECTORIZER_PATH = "vectorizer.pkl"


# ============================================================================
# TRAINING PIPELINE
# ============================================================================

def train_and_save_model():
    """
    Train the TF-IDF + Multinomial Naive Bayes model and save it.
    
    Returns:
        tuple: (vectorizer, classifier, pipeline)
    """
    print("=" * 70)
    print("TRAINING PHASE")
    print("=" * 70)
    
    print(f"\nTraining data: {len(TRAINING_REQUESTS)} requests")
    for i, (req, label) in enumerate(zip(TRAINING_REQUESTS, TRAINING_LABELS), 1):
        print(f"  {i}. {req} -> {label}")
    
    # Create TF-IDF Vectorizer
    vectorizer = TfidfVectorizer(
        max_features=100,
        stop_words='english',
        lowercase=True,
        min_df=1
    )
    
    # Create Multinomial Naive Bayes classifier
    classifier = MultinomialNB()
    
    # Create pipeline
    pipeline = Pipeline([
        ('tfidf', vectorizer),
        ('classifier', classifier)
    ])
    
    # Train the model
    pipeline.fit(TRAINING_REQUESTS, TRAINING_LABELS)
    
    print("\n✓ Model training completed")
    
    # Save the model and vectorizer
    joblib.dump(pipeline, MODEL_PATH)
    print(f"✓ Model saved to: {MODEL_PATH}")
    
    # Also save individual components for flexibility
    joblib.dump(vectorizer, VECTORIZER_PATH)
    print(f"✓ Vectorizer saved to: {VECTORIZER_PATH}")
    
    return vectorizer, classifier, pipeline


# ============================================================================
# MODEL LOADING
# ============================================================================

def load_model():
    """
    Load the trained model and vectorizer from disk.
    
    Returns:
        Pipeline: The trained pipeline
    """
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    
    print("\n" + "=" * 70)
    print("LOADING PHASE")
    print("=" * 70)
    
    pipeline = joblib.load(MODEL_PATH)
    print(f"\n✓ Model loaded from: {MODEL_PATH}")
    
    if os.path.exists(VECTORIZER_PATH):
        vectorizer = joblib.load(VECTORIZER_PATH)
        print(f"✓ Vectorizer loaded from: {VECTORIZER_PATH}")
    
    return pipeline


# ============================================================================
# INFERENCE FUNCTIONS
# ============================================================================

def classify_request(text, pipeline):
    """
    Classify a request text into a category using the trained model.
    
    Args:
        text (str): The request text to classify
        pipeline: The trained pipeline
    
    Returns:
        str: The predicted category
    """
    prediction = pipeline.predict([text])[0]
    confidence = pipeline.predict_proba([text]).max()
    
    return prediction, confidence


def assign_agent(category):
    """
    Assign an agent to handle the request based on its category.
    
    Args:
        category (str): The request category
    
    Returns:
        str: The assigned agent
    """
    agent = CATEGORY_TO_AGENT.get(category, DEFAULT_AGENT)
    return agent


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution function."""
    
    # Train and save the model
    vectorizer, classifier, pipeline = train_and_save_model()
    
    # Load the model
    loaded_pipeline = load_model()
    
    # Inference phase
    print("\n" + "=" * 70)
    print("INFERENCE & ASSIGNMENT PHASE")
    print("=" * 70)
    
    # Test request
    test_request = "I need my transcript urgently"
    print(f"\nTest Request: \"{test_request}\"")
    
    # Classify the request
    predicted_category, confidence = classify_request(test_request, loaded_pipeline)
    print(f"\nPredicted Category: {predicted_category}")
    print(f"Confidence Score: {confidence:.4f}")
    
    # Assign to agent
    assigned_agent = assign_agent(predicted_category)
    print(f"Assigned Agent: {assigned_agent}")
    
    # Additional test cases
    print("\n" + "-" * 70)
    print("ADDITIONAL TEST CASES")
    print("-" * 70)
    
    test_cases = [
        "I would like to take a week off",
        "Can we reschedule the meeting?",
        "I have a problem with the charges",
        "Need a room for presentation",
        "Something unclear about course requirements"
    ]
    
    for test_text in test_cases:
        category, conf = classify_request(test_text, loaded_pipeline)
        agent = assign_agent(category)
        print(f"\nRequest: \"{test_text}\"")
        print(f"  → Category: {category} (confidence: {conf:.4f})")
        print(f"  → Assigned to: {agent}")
    
    print("\n" + "=" * 70)
    print("SYSTEM DEMONSTRATION COMPLETE")
    print("=" * 70)


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    main()

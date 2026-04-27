import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, confusion_matrix
import os

def evaluate_model(model, X_test, y_test, model_name: str) -> dict:
    """Evaluates the given model and prints metrics."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else y_pred
    
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'auc_roc': roc_auc_score(y_test, y_prob)
    }
    
    print(f"--- {model_name} Performance ---")
    for k, v in metrics.items():
        print(f"{k.capitalize()}: {v:.4f}")
    print("\n")
    return metrics

def plot_roc_curve(models_dict, X_test, y_test):
    """Plots ROC curves for all models in models_dict on a single figure, saves it to outputs."""
    plt.figure(figsize=(10, 8))
    
    for name, model in models_dict.items():
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else model.predict(X_test)
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc_score = roc_auc_score(y_test, y_prob)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc_score:.3f})")
        
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves Comparison')
    plt.legend(loc='lower right')
    plt.tight_layout()
    
    os.makedirs('../outputs', exist_ok=True)
    plt.savefig('../outputs/roc_curves.png')
    plt.show()

def plot_confusion_matrix(model, X_test, y_test, model_name: str):
    """Scores, computes, plots and saves a confusion matrix heatmap."""
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title(f'Confusion Matrix: {model_name}')
    plt.tight_layout()
    
    # Save the plot
    os.makedirs('../outputs', exist_ok=True)
    file_name = model_name.replace(' ', '_').lower()
    plt.savefig(f'../outputs/cm_{file_name}.png')
    plt.show()
